# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Compressed KV decoding with one query per request."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

from .avsg_utils import BLOCK_SIZE, KV_DIM, SEED, compile_match_copy, make_caches, make_selection, match_copy

pytestmark = pytest.mark.usefixtures("avsg_extension")

TOPK = 512
RATIO = 4
CONTEXT = 32768
STEPS = 128


def _decode_steps(generator, steps):
    """Cross compression boundaries at different steps in the two requests."""
    for step in range(steps):
        lengths = torch.tensor([4095 + step, CONTEXT - steps + step], dtype=torch.int32)
        compressed = lengths // RATIO
        ids = torch.stack([torch.randperm(n, dtype=torch.int32, generator=generator)[:TOPK] for n in compressed])
        yield lengths, compressed, ids


def _full_cache(generator):
    blocks = 2 * CONTEXT // RATIO // BLOCK_SIZE
    full_table = torch.randperm(blocks, dtype=torch.int32, generator=generator).view(2, -1)
    full_rope, full_cache = make_caches(blocks, rope_dim=1)
    return full_rope, full_cache, full_table


@pytest.mark.parametrize(
    "capacity,steps,compiled",
    [
        (512, STEPS, False),
        (512, STEPS, True),
        (512, 15, False),
        (1024, 15, False),
        (2048, 15, False),
        (4096, 15, False),
        (8192, 15, False),
    ],
)
@torch.no_grad()
def test_avsg_compressed_decode(capacity, steps, compiled):
    run = compile_match_copy() if compiled else match_copy
    generator = torch.Generator().manual_seed(SEED)
    full_rope, full_cache, full_table = _full_cache(generator)
    full_table_npu = full_table.npu()
    full = full_cache.cpu().flatten(0, 1)
    rope, cache, table, status = make_selection(2, capacity, rope_dim=1)
    q_seq = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    for step, (_, compressed, ids) in enumerate(_decode_steps(generator, steps)):
        indices = ids.view(2, 1, 1, TOPK).npu()
        hits, count = run(
            rope, cache, table, status, indices, full_rope, full_cache, full_table_npu, compressed.npu(), q_seq
        )
        assert (hits.cpu() + count.cpu().flatten() == TOPK).all()
        slots = indices.cpu().view_as(ids)
        assert ((slots >= 0) & (slots < capacity)).all()
        source = full_table.gather(1, ids.long() // BLOCK_SIZE) * BLOCK_SIZE + ids % BLOCK_SIZE
        target = table.cpu().gather(1, slots.long() // BLOCK_SIZE) * BLOCK_SIZE + slots % BLOCK_SIZE
        actual = cache.cpu().flatten(0, 1)[target]
        torch.testing.assert_close(actual, full[source], rtol=0, atol=0, msg=f"KV mismatch at step {step}")


@pytest.mark.parametrize("steps,compare_reset", [(128, False), (1024, True)])
@torch.no_grad()
def test_avsg_sharedkv_decode(steps, compare_reset):
    """Compare SharedKV on full pages, reused selections and selections rebuilt at every step."""
    if get_ascend_device_type() == AscendDeviceType.A5:
        pytest.skip("The BF16 SharedKV operator is built on A2 and A3")
    ops = torch.ops._C_ascend
    batch, heads = 2, 64
    generator = torch.Generator().manual_seed(SEED)
    full_rope, full_cache, full_table = _full_cache(generator)
    full_table = full_table.npu()
    blocks = batch * CONTEXT // BLOCK_SIZE
    ori_table = torch.randperm(blocks, dtype=torch.int32, generator=generator).view(batch, -1).npu()
    ori_kv = torch.randn((blocks, BLOCK_SIZE, 1, KV_DIM), dtype=torch.bfloat16, generator=generator).npu()
    query = torch.randn((batch, heads, KV_DIM), dtype=torch.bfloat16, generator=generator).npu()
    sinks = torch.randn(heads, dtype=torch.float32, generator=generator).npu()
    cu_q = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
    selections = [(True, make_selection(batch, TOPK, rope_dim=1))]
    if compare_reset:
        selections.append((False, make_selection(batch, TOPK, rope_dim=1)))

    for step, (lengths, compressed, ids) in enumerate(_decode_steps(generator, steps)):
        args = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=lengths.npu(),
            cmp_ratio=RATIO,
            ori_win_left=BLOCK_SIZE - 1,
            layout_q="TND",
            layout_kv="PA_ND",
        )
        metadata = ops.npu_sparse_attn_sharedkv_metadata(
            heads, 1, KV_DIM, batch_size=batch, max_seqlen_q=1, max_seqlen_kv=CONTEXT, cmp_topk=TOPK, **args
        )
        args.update(
            q=query,
            ori_kv=ori_kv,
            ori_block_table=ori_table,
            sinks=sinks,
            metadata=metadata,
            softmax_scale=1 / 24,
        )
        indices = ids.unsqueeze(1).npu()
        expected = ops.npu_sparse_attn_sharedkv(
            cmp_kv=full_cache.unsqueeze(2), cmp_block_table=full_table, cmp_sparse_indices=indices, **args
        )[0]
        kv_seq = compressed.npu()
        for reuse, (rope, cache, table, status) in selections:
            if not reuse:
                status.fill_(-1)
            slots = indices.clone()
            hits, _ = match_copy(rope, cache, table, status, slots, full_rope, full_cache, full_table, kv_seq, cu_q[1:])
            if step == 1:
                assert ((hits.cpu() > 0) == reuse).all()
            actual = ops.npu_sparse_attn_sharedkv(
                cmp_kv=cache.unsqueeze(2), cmp_block_table=table, cmp_sparse_indices=slots, **args
            )[0]
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
