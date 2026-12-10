# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""AVSG direct Host decode runtime, worker, and scheduler adapter under HiSparse."""

import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu
import triton
import triton.language as tl
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backend import max_decode_query_len

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.c8 import c8_storage_view, compact_c8_indices
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


def configure_avsg_scheduler(coord) -> None:
    """Disable Resident KV allocation/transfers while publishing Host blocks directly."""
    for rm in coord.resident_managers:
        rm.get_num_blocks_to_allocate = lambda *a, **k: 0
        rm.allocate_external_computed_blocks = rm.add_local_computed_blocks = lambda *a, **k: None
        rm.allocate_new_blocks = lambda *a, **k: []
    coord.resident_managers = ()

    def _ready(rid: str, tokens: int) -> None:
        st = coord._get_request_state(rid)
        st.ready_prefix_pages = max(st.ready_prefix_pages, tokens // coord.host_manager.block_size)

    orig_publish = coord.publish_when_ready
    coord.complete_host_import = lambda rid, n: (_ready(rid, n), coord._publish_host_blocks_if_ready(rid))
    coord.publish_when_ready = lambda req, n, ret, *, replay_boundaries: (
        None if req.request_id in coord._pending_imports else _ready(req.request_id, min(n, req.num_computed_tokens)),
        orig_publish(req, n, ret, replay_boundaries=replay_boundaries),
    )[-1]
    for hm in coord.hot_managers:
        hm.get_num_blocks_to_allocate = lambda rid, *a, _hm=hm, **k: _hm.get_num_required_blocks(rid)
        orig = hm.allocate_new_blocks
        hm.allocate_new_blocks = lambda rid, n, m, _hm=hm, _orig=orig: _hm.require_hot(rid) or _orig(rid, n, m)


@triton.jit
def _update_plan_rows(
    previous, previous_source, old_state, old_epochs, new_source, state, epochs, first, status,
    cols: tl.constexpr, src_stride: tl.constexpr, src_col_stride: tl.constexpr, saved_stride: tl.constexpr,
    page: tl.constexpr, tile: tl.constexpr, status_width: tl.constexpr, status_tile: tl.constexpr,
):
    row = tl.program_id(0)
    prior, start = tl.load(previous + row), tl.load(first + row)
    sid, epoch = tl.load(state + row), tl.load(epochs + row)
    changed = (start < prior) | (sid != tl.load(old_state + row)) | (epoch != tl.load(old_epochs + row))
    prior_pages = (tl.maximum(prior, 0) + page - 1) // page
    for offset in range(0, cols, tile):
        col = offset + tl.arange(0, tile)
        src = tl.load(new_source + row * src_stride + col * src_col_stride, mask=col < cols, other=0)
        addr = previous_source + row * saved_stride + col
        diff = ((col < prior_pages) & (src != tl.load(addr, mask=col < cols, other=0))).to(tl.int32)
        changed |= tl.max(diff, 0) != 0
        tl.store(addr, src, mask=col < cols)
    if changed:
        for offset in range(0, status_width, status_tile):
            word = offset + tl.arange(0, status_tile)
            tl.store(status + row * status_width + word, -1, mask=word < status_width)
    tl.store(previous + row, start + 1)
    tl.store(old_state + row, sid)
    tl.store(old_epochs + row, epoch)


def _layout_cache():
    s = torch.npu.current_stream().npu_stream
    return get_forward_context().__dict__.setdefault("_avsg_query_layouts", {}).setdefault(s, {})


def bind(handle):
    rt = handle.runtime
    hot, reg = rt.hot.cache, rt.host_pool.registered._hisparse_registration
    key = (hot.data_ptr(), hot.stride(), id(reg))
    if getattr(handle, "_avsg_view_key", None) == key:
        return handle._avsg_view
    worker, gid = handle._avsg_worker, id(rt.index_group)
    if gid not in worker.groups:
        assert rt.is_group_leader
        if not hasattr(torch.ops.custom, "npu_avsg_match"):
            base = Path(__file__).parent
            cands = (os.environ.get("AVSG_PAIR"), base / "avsg_pair.so", base / "avsg" / "avsg_pair.so")
            torch.ops.load_library(str(next((Path(p) for p in cands if p and Path(p).is_file()), cands[1])))
        tbl, page, mr = rt.hot_block_table, hot.size(1), rt.max_num_reqs
        worker.groups[gid] = SimpleNamespace(
            table=tbl, page_size=page, previous=tbl.new_full((mr,), -1), state=tbl.new_full((mr,), -1),
            epochs=tbl.new_full((mr,), -1), previous_source=tbl.new_full((mr, handle.source_block_table.size(1)), -1),
            hot_lengths=tbl.new_full((tbl.size(0),), tbl.size(1) * page),
            status=tbl.new_full((tbl.size(0), 2 * tbl.size(1) * page), -1),
        )
    flat, page, stride_rows, _ = c8_storage_view(hot)
    pages = rt.host_cache.view(-1, page, rt.host_cache.size(-1))
    st = torch_npu._C._construct_storage_from_data_pointer(reg.address_of(pages), reg.device, pages.nbytes)
    source = torch.empty(0, device=reg.device, dtype=pages.dtype).set_(st, 0, pages.size(), pages.stride())
    pa_bs = math.gcd(stride_rows, page)
    assert pa_bs >= 16 and pa_bs % 16 == 0, f"AVSG PA_BSND requires 16-aligned gcd({stride_rows}, {page})"
    pa_hot = hot.unsqueeze(2) if stride_rows == page else flat.view(-1, pa_bs, 1, rt.row_width)
    g = worker.groups[gid]
    view = (g, source, hot, source[:, :, :0], hot[:, :, :0], pa_hot, stride_rows // pa_bs, page // pa_bs)
    handle._avsg_view, handle._avsg_view_key = view, key
    return view


def write_target(handle, meta, rows):
    group, source, hot, *_ = bind(handle)
    writer, cache, slots = handle._avsg_worker.writer, _layout_cache(), handle.mirror_slot_mapping
    st = handle.runtime.request_state_indices
    key = (writer, slots, st, meta.req_id_per_token, meta.query_start_loc, meta.num_reqs, meta.num_actual_tokens, rows)
    if key not in cache:
        s = slots[:rows]
        cache[key] = torch.full_like(s, -1)
        if writer:
            owner = meta.req_id_per_token[: s.numel()].long().clamp(0, meta.num_reqs - 1)
            q_end = meta.query_start_loc[-1:].clamp_max(meta.num_actual_tokens)
            live = (torch.arange(s.numel(), device=s.device) < q_end) & (st[owner] >= 0)
            cache[key] = torch.where(live & (s >= group.page_size), s, -1)
    return (source if writer else hot[:1]), cache[key]


def run(impl, q, rope, topk, meta, qends, lengths):
    handle = impl.hisparse_cache
    group, source, hot, empty_src, empty_dst, pa_hot, page_stride, sub_pages = bind(handle)
    worker, rt = handle._avsg_worker, handle.runtime
    if worker.marker is not None:
        dist.all_reduce(worker.marker, group=worker.tp.device_group)
    if meta.num_prefills:
        if rt.is_group_leader:
            group.state[: meta.num_reqs].fill_(-1)
        rows, n = meta.num_actual_tokens, meta.num_reqs
        out = AscendSFAImpl._execute_sparse_flash_attention_process(
            impl, q[:rows], None if rope is None else rope[:rows], (source.unsqueeze(2),), topk[:rows], meta,
            qends[:n], lengths[:n], block_table=handle.source_block_table[:n],
        )
        return out if out.shape[0] >= q.shape[0] else torch.cat((out, torch.zeros_like(q[out.shape[0] :])), dim=0)
    if rt.is_group_leader:
        n, tokens, cache = qends.numel(), min(q.shape[0], topk.shape[0]), _layout_cache()
        src_table = handle.source_block_table[:n]
        qkey = (qends, lengths, rt.request_state_indices, meta.req_id_per_token, tokens, meta.num_actual_tokens)
        if qkey not in cache:
            length, st = lengths[:n].reshape(n).int(), rt.request_state_indices[:n]
            ends = qends.int().clamp_max(min(tokens, meta.num_actual_tokens))
            end = torch.where((st >= 0) & (length > 0), ends, 0).amax()
            ends, owner = torch.minimum(ends, end), meta.req_id_per_token[:tokens].long().clamp(0, n - 1)
            pos = torch.arange(tokens, device=ends.device)
            live = (pos < end) & (st[owner] >= 0) & (length[owner] > 0)
            first = length - torch.diff(ends, prepend=ends.new_zeros(1))
            active = (st >= 0) & (length > first)
            padded, causal = pos >= torch.where(active, ends, 0).amax(), length[owner] - ends[owner] + pos + 1
            cache[qkey] = (torch.where(active, length, 0), st, ends, live, first, padded, causal)
        length, st, ends, live, first, padded, causal = cache[qkey]
        cols, width = src_table.size(1), group.status.size(1)
        _update_plan_rows[(n,)](
            group.previous, group.previous_source, group.state, group.epochs, src_table, st, worker.row_epochs[:n],
            first, group.status, cols, src_table.stride(0), src_table.stride(1), group.previous_source.stride(0),
            group.page_size, min(triton.next_power_of_2(cols), 1024), width, min(triton.next_power_of_2(width), 1024),
        )
        logical = topk[:tokens].reshape(tokens, -1).int()
        remapped = torch.where(live[:, None] & (logical >= 0) & (logical < causal[:, None]), logical, -1)
        remapped = remapped.unsqueeze(1).contiguous()
        _, pairs, count = torch.ops.custom.npu_avsg_match(
            group.table[:n], group.status[:n], remapped, src_table, length, ends,
            selection_topk_block_size=1, kv_block_size=group.page_size,
        )
        count.masked_fill_(padded[:, None], 0)
        remapped.masked_fill_(padded[:, None, None], -1)
        selected = compact_c8_indices(remapped.flatten(1)).view_as(remapped)
        if tokens < q.shape[0]:
            selected = torch.nn.functional.pad(selected, (0, 0, 0, 0, 0, q.shape[0] - tokens), value=-1)
        cap, last = group.table.size(1) * group.page_size, selected.flatten(1).amax(dim=1)
        pos, starts = torch.arange(last.numel(), device=ends.device), torch.cat((ends.new_zeros(1), ends[:-1]))
        req_max = torch.where((pos >= starts[:, None]) & (pos < ends[:, None]), last, -1).amax(dim=1) + 1
        eff = torch.maximum(length.clamp_max(cap), req_max).clamp_min(1)
        group.hot_lengths[:n].copy_(torch.where((ends > starts) & (length > 0), eff, cap))
        pa_table = group.table[:n] * page_stride if page_stride > 1 else group.table[:n]
        if sub_pages > 1:
            sub = torch.arange(sub_pages, device=pa_table.device, dtype=torch.int32)
            pa_table = (pa_table.unsqueeze(-1) + sub).flatten(1)
        group.step = (selected, ends, pairs, count, pa_table)
    selected, ends, pairs, count, pa_table = group.step
    torch.ops.custom.npu_avsg_copy(empty_dst, hot, empty_src, source, ends, pairs, count)
    return DeviceOperator.execute_sparse_flash_attention_process(
        impl, q, rope, (pa_hot,), selected, meta, ends, group.hot_lengths[: ends.numel()],
        block_table=pa_table, sparse_mode=0,
    )


class AVSGConnectorWorker(_core.HiSparseConnectorWorker):
    def initialize(
        self, cache_handles, cache_layer_names, max_num_reqs, host_num_blocks, device, pinned_host_pools,
        *, shared_host_region=None, is_host_writer=True, host_leader_rank=0,
    ):
        max_q, ctx = max_decode_query_len(self.vllm_config), self.vllm_config.compilation_config.static_forward_context
        assert not self._initialized and 1 <= max_q <= 4
        for name, h in zip(cache_layer_names, cache_handles, strict=True):
            rt, impl = h.runtime, ctx[name].impl
            ok = impl.enable_sparse_sfa_c8 and impl.preprocess_type == PreprocessType.PROLOG_V3 and not impl.pcp_enabled
            assert ok and rt.kv_dtype == torch.int8 and 0 < impl.topk <= 2048 and rt.region_stride >= max_q * impl.topk
        rt0, tp = cache_handles[0].runtime, get_tp_group()
        cfg = getattr(rt0.host_pool, "vllm_config", None)
        mgr = (
            AscendHiSparseOffloadManager.from_host_pool(rt0.host_pool)
            if shared_host_region is not None or (cfg is not None and uses_memfabric_pd(cfg.kv_transfer_config))
            else None
        )
        shared = mgr.shared_region if mgr is not None else shared_host_region
        writer = mgr.is_host_writer if mgr is not None else is_host_writer
        self.__dict__.update(
            tp=tp, groups={}, owners=(), epoch=0, writer=writer, _initialized=True,
            row_epochs=rt0.hot_block_table.new_zeros((max_num_reqs,)),
            marker=rt0.hot_block_table.new_zeros(1) if (shared is not None and tp.world_size > 1) else None,
            host_num_blocks=host_num_blocks, pinned_host_pools=pinned_host_pools,
            shared_host_region=shared, is_host_writer=writer,
            cache_handles=cache_handles, request_state_indices=rt0.request_state_indices,
            host_caches=tuple(h.runtime.host_cache for h in cache_handles), _slot_mapping_staging=None,
            dma_stream=None, _completed_host_copy_dst_ids=[], _pending_invalid_block_ids=[],
            _enqueued_transfer_ids=[], _pending_transfer_events=(),
        )
        for h in cache_handles:
            h._avsg_worker, h._avsg_view, h._avsg_view_key = self, None, None

    def start_step(self, metadata, request_state_indices, request_ids=None, num_tokens=0) -> None:
        assert not (metadata.command and metadata.command.page_transfers)
        if self.shared_host_region is not None and not num_tokens:
            self.tp.barrier()
        if metadata.host_block_copies:
            self._copy_host_blocks(metadata.host_block_copies, torch.accelerator.current_stream())
        if request_state_indices is not None:
            self.set_request_state_indices(request_state_indices)
        ids = tuple(request_ids or ())
        if not ids or ids != self.owners:
            self.epoch += 1
            n, prev = self.row_epochs.numel(), self.owners
            changed = [i for i in range(n) if i >= len(ids) or i >= len(prev) or prev[i] != ids[i]]
            self.row_epochs[changed] = self.epoch
            self.owners = ids

    def _noop(self, *a, **k):
        return None

    prepare_forward = finish_forward = get_kv_connector_stats = _noop

    def reset_hot_state(self) -> None:
        self.epoch += 1
        self.row_epochs.fill_(self.epoch)

    def shutdown(self) -> None:
        if self._initialized:
            for h in self.cache_handles:
                h._avsg_view = h._avsg_view_key = h._avsg_worker = None
            super().shutdown()
