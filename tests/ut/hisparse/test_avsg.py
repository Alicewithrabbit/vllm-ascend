# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AVSG direct Host decode on unpatched vLLM Core."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.hisparse import avsg, avsg_enabled


def test_avsg_enabled_defaults_false_and_reads_hisparse_or_connector_config():
    assert not avsg_enabled(None)
    assert not avsg_enabled(NS(attention_config=NS(hisparse_config=NS()), kv_transfer_config=None))
    assert avsg_enabled(NS(attention_config=NS(hisparse_config=NS(enable_avsg=True)), kv_transfer_config=None))
    cfg_conn = NS(
        attention_config=NS(hisparse_config=NS()),
        kv_transfer_config=NS(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": {"enable_avsg": True}},
                    {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {}},
                ]
            },
        ),
    )
    assert avsg_enabled(cfg_conn)


def test_configure_avsg_scheduler_disables_resident_and_publishes_host():
    rm = NS(
        get_num_blocks_to_allocate=lambda *a, **k: 99,
        allocate_external_computed_blocks=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should be no-op")),
        allocate_new_blocks=lambda *a, **k: [object()],
        add_local_computed_blocks=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should be no-op")),
    )
    required = set()
    hm = NS(
        blocks_per_request=64,
        req_to_blocks={},
        get_num_required_blocks=lambda req_id: 64,
        get_num_blocks_to_allocate=lambda *a, **k: 0,
        require_hot=lambda req_id: required.add(req_id),
        allocate_new_blocks=lambda req_id, n, m: [req_id] if req_id in required else [],
    )
    states = {}
    published = []
    coord = NS(
        resident_managers=(rm,),
        hot_managers=(hm,),
        host_manager=NS(block_size=128),
        _pending_imports={"imp": 256},
        _get_request_state=lambda rid: states.setdefault(rid, NS(ready_prefix_pages=0)),
        _publish_host_blocks_if_ready=lambda rid: published.append((rid, states[rid].ready_prefix_pages)),
        publish_when_ready=lambda req, n, ret, *, replay_boundaries: published.append(("pub", req.request_id, states[req.request_id].ready_prefix_pages)),
    )
    avsg.configure_avsg_scheduler(coord)
    assert coord.resident_managers == ()
    assert rm.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 0
    assert rm.allocate_new_blocks("r1", 128, 128) == []
    assert hm.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 64
    assert hm.allocate_new_blocks("r1", 128, 128) == ["r1"]
    coord.complete_host_import("imp", 512)
    assert ("imp", 4) in published
    coord.publish_when_ready(NS(request_id="r1", num_computed_tokens=384), 384, None, replay_boundaries=())
    assert ("pub", "r1", 3) in published


def _make_strided_handle(index_group, leader, table, backing, stride_rows, offset_rows, width=656, page=128):
    hot = backing.as_strided((4, page, width), (stride_rows * width, width, 1), offset_rows * width)
    rt = NS(
        index_group=index_group,
        is_group_leader=leader,
        max_num_reqs=2,
        region_stride=512,
        row_width=width,
        kv_dtype=torch.int8,
        hot=NS(cache=hot),
        hot_block_table=table,
        host_cache=torch.zeros((8 * page, width), dtype=torch.int8),
        host_pool=NS(shared_region=None, registered=NS(_hisparse_registration=object())),
        request_state_indices=torch.tensor([0, 1], dtype=torch.int32),
    )
    return NS(
        runtime=rt,
        source_block_table=torch.zeros((2, 8), dtype=torch.int32),
        mirror_slot_mapping=torch.arange(128, 136, dtype=torch.int32),
        draft_layer=False,
        unbind_cache=Mock(),
    )


def test_strided_hot_bind_rebind_and_worker_lifecycle():
    page, width = 128, 656
    gid = object()
    table = torch.ones((2, 4), dtype=torch.int32)
    backing = torch.zeros((20 * page * width,), dtype=torch.int8)
    # Non-contiguous PA16-aligned stride (544 rows/page -> gcd(544, 128)=32, page_stride=17, sub_pages=4).
    h1 = _make_strided_handle(gid, True, table, backing, 544, 0)
    h2 = _make_strided_handle(gid, False, table, backing, 544, 128)
    impl = NS(enable_sparse_sfa_c8=True, preprocess_type=avsg.PreprocessType.PROLOG_V3, pcp_enabled=False, topk=128)
    cfg = NS(
        attention_config=NS(hisparse_config=NS()),
        kv_transfer_config=NS(kv_connector="HiSparseConnector", kv_connector_extra_config={"enable_avsg": True}),
        additional_config={},
        speculative_config=None,
        model_config=NS(enforce_eager=True),
        parallel_config=NS(tensor_parallel_size=1),
        compilation_config=NS(static_forward_context={"l0": NS(impl=impl), "l1": NS(impl=impl)}),
    )
    worker = object.__new__(avsg.AVSGConnectorWorker)
    worker.vllm_config = cfg
    worker.backend = NS(is_current_stream_capturing=lambda: False)
    worker._initialized = False
    tp = NS(world_size=1, rank_in_group=0, device_group=object())
    with (
        patch.object(avsg, "max_decode_query_len", return_value=4),
        patch.object(avsg, "get_tp_group", return_value=tp),
    ):
        worker.initialize([h1, h2], ["l0", "l1"], 2, 8, torch.device("cpu"), [])
    assert worker._initialized
    worker.start_step(NS(command=None, host_block_copies=()), torch.tensor([0, 1], dtype=torch.int32), ["r0", "r1"], 2)
    assert worker.take_transfer_updates() == ([], [])
    reg = NS(address_of=lambda p: p.data_ptr(), device=torch.device("cpu"))
    h1.runtime.host_pool.registered._hisparse_registration = reg
    h2.runtime.host_pool.registered._hisparse_registration = reg
    with (
        patch.object(torch.ops, "load_library"),
        patch.object(
            avsg.torch_npu._C,
            "_construct_storage_from_data_pointer",
            side_effect=lambda *a: h1.runtime.host_cache.untyped_storage(),
        ),
    ):
        v1 = avsg.bind(h1)
        v2 = avsg.bind(h2)
        assert v1[0] is v2[0]
        assert v1[2].stride() == (544 * width, width, 1)
        assert v1[4].shape == (4, page, 0)
        assert v1[5].is_contiguous() and v1[5].shape[1:] == (32, 1, width)
        assert (v1[6], v1[7]) == (17, 4)
        # Rebinding hot cache automatically refreshes cached view.
        new_backing = torch.zeros_like(backing)
        h1.runtime.hot = NS(cache=new_backing.as_strided((4, page, width), (544 * width, width, 1), 0))
        v1_new = avsg.bind(h1)
        assert v1_new[0] is v1[0]
        assert v1_new[2].data_ptr() == new_backing.data_ptr()
    with (
        patch("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.release_pinned_state"),
        patch("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.drop_hisparse_host_pool"),
    ):
        worker.shutdown()
    assert not worker._initialized
    assert h1._avsg_view is None


def test_decode_hot_lengths_and_tp_sync():
    page, width = 128, 656
    table = torch.ones((4, 64), dtype=torch.int32)
    backing = torch.zeros((8 * page * width,), dtype=torch.int8)
    h = _make_strided_handle(object(), True, table, backing, 256, 0)
    h.runtime.max_num_reqs = 4
    h.runtime.request_state_indices = torch.tensor([0, 1, -1, 3], dtype=torch.int32)
    h.source_block_table = table
    worker = NS(
        row_epochs=torch.zeros(4, dtype=torch.int32),
        max_queries=4,
        tp=NS(world_size=8, rank_in_group=1, device_group=object()),
        writer=False,
        marker=torch.zeros(1, dtype=torch.int32),
        groups={},
    )
    h._avsg_worker = worker
    tbl = h.runtime.hot_block_table
    group = NS(
        table=tbl, page_size=page, previous=tbl.new_full((4,), -1), state=tbl.new_full((4,), -1),
        epochs=tbl.new_full((4,), -1), previous_source=tbl.new_full((4, h.source_block_table.size(1)), -1),
        hot_lengths=tbl.new_full((4,), 64 * page), status=tbl.new_full((4, 2 * 64 * page), -1),
    )
    worker.groups[id(h.runtime.index_group)] = group
    pa_hot = backing[: 7 * page * width].view(-1, page, 1, width)
    h._avsg_view = (
        group,
        h.runtime.hot.cache,
        h.runtime.hot.cache,
        h.runtime.hot.cache[:, :, :0],
        h.runtime.hot.cache[:, :, :0],
        pa_hot,
        2,
        1,
    )
    h._avsg_view_key = (
        h.runtime.hot.cache.data_ptr(),
        h.runtime.hot.cache.stride(),
        id(h.runtime.host_pool.registered._hisparse_registration),
    )

    events = []
    observed = {}

    def fake_match(tbl, status, slots, *args, **kwargs):
        slots.fill_(-1)
        slots[2, 0, 1] = 1500
        return None, None, slots.new_zeros(12, 1)

    def fake_sfa(impl, q, rope, kv, indices, meta, ends, hot_lens, **kwargs):
        events.append("sfa")
        observed["hot_lens"] = hot_lens.tolist()
        observed["pa_table_00"] = int(kwargs["block_table"][0, 0])
        observed["pa_contig"] = kv[0].is_contiguous()
        return torch.zeros_like(q)

    impl = NS(hisparse_cache=h)
    meta = NS(num_prefills=0, num_actual_tokens=12, req_id_per_token=torch.tensor([0, 1, 3]).repeat_interleave(4))
    ends = torch.tensor([4, 8, 8, 12], dtype=torch.int32)
    lengths = torch.tensor([1224, 33, 0, 9550], dtype=torch.int32)
    with (
        patch.object(avsg, "_layout_cache", return_value={}),
        patch.object(avsg.dist, "all_reduce", side_effect=lambda *a, **k: events.append("publish")),
        patch.object(avsg, "_update_plan_rows", create=True) as upd,
        patch.object(torch.ops.custom, "npu_avsg_match", fake_match, create=True),
        patch.object(torch.ops.custom, "npu_avsg_copy", side_effect=lambda *a: events.append("copy"), create=True),
        patch.object(avsg.DeviceOperator, "execute_sparse_flash_attention_process", fake_sfa),
    ):
        upd.__getitem__.return_value = lambda *a, **k: None
        avsg.run(impl, torch.empty(16, 1), None, torch.zeros(12, 1, 2, dtype=torch.int32), meta, ends, lengths)
    assert events == ["publish", "copy", "sfa"]
    assert observed == {"hot_lens": [1501, 33, 8192, 8192], "pa_table_00": 2, "pa_contig": True}


def test_host_mirror_overlap_skips_avsg_worker():
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    assert avsg.AVSGConnectorWorker is not AscendHiSparseConnectorWorker
    assert not issubclass(avsg.AVSGConnectorWorker, AscendHiSparseConnectorWorker)


def test_avsg_worker_standalone_vs_shared_pd_writer_and_marker():
    page, width = 128, 656
    table = torch.ones((2, 4), dtype=torch.int32)
    backing = torch.zeros((8 * page * width,), dtype=torch.int8)
    impl = NS(enable_sparse_sfa_c8=True, preprocess_type=avsg.PreprocessType.PROLOG_V3, pcp_enabled=False, topk=128)
    base_cfg = lambda kv_cfg: NS(
        attention_config=NS(hisparse_config=NS()),
        kv_transfer_config=kv_cfg,
        compilation_config=NS(static_forward_context={"l0": NS(impl=impl)}),
    )

    # 1. Standalone private Host on TP8 follower: writes locally, no cross-TP marker barrier.
    h_private = _make_strided_handle(object(), True, table, backing, 256, 0)
    h_private.runtime.host_pool.vllm_config = base_cfg(None)
    w_priv = object.__new__(avsg.AVSGConnectorWorker)
    w_priv.vllm_config = h_private.runtime.host_pool.vllm_config
    w_priv._initialized = False
    with (
        patch.object(avsg, "max_decode_query_len", return_value=4),
        patch.object(avsg, "get_tp_group", return_value=NS(world_size=8, rank_in_group=3, device_group=object())),
    ):
        w_priv.initialize([h_private], ["l0"], 2, 8, torch.device("cpu"), [], is_host_writer=True)
    assert w_priv.writer is True
    assert w_priv.marker is None
    assert w_priv.shared_host_region is None

    # 2. Shared PD Host on TP8 follower: manager supplies shared region & writer=False -> marker active.
    shared_region = object()
    pd_kv_cfg = NS(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                },
            ]
        },
    )
    h_pd = _make_strided_handle(object(), True, table, backing, 256, 0)
    h_pd.runtime.host_pool.vllm_config = base_cfg(pd_kv_cfg)
    w_pd = object.__new__(avsg.AVSGConnectorWorker)
    w_pd.vllm_config = h_pd.runtime.host_pool.vllm_config
    w_pd._initialized = False
    fake_mgr = NS(shared_region=shared_region, is_host_writer=False)
    with (
        patch.object(avsg, "max_decode_query_len", return_value=4),
        patch.object(avsg, "get_tp_group", return_value=NS(world_size=8, rank_in_group=3, device_group=object())),
        patch.object(avsg.AscendHiSparseOffloadManager, "from_host_pool", return_value=fake_mgr),
    ):
        w_pd.initialize([h_pd], ["l0"], 2, 8, torch.device("cpu"), [])
    assert w_pd.writer is False
    assert w_pd.is_host_writer is False
    assert w_pd.shared_host_region is shared_region
    assert w_pd.marker is not None
