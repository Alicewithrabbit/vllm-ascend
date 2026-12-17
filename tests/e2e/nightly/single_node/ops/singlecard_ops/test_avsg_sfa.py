# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Compare sparse flash attention on the full and AVSG-selected paged caches."""

from itertools import product

import pytest
import torch

from .avsg_utils import BLOCK_SIZE, KV_DIM, ROPE_DIM, SEED, make_caches, make_selection, match_copy

pytestmark = pytest.mark.usefixtures("avsg_extension")


@pytest.mark.parametrize(
    "steps,extra_blocks,extra_tokens,extra_heads",
    [(128, 0, 0, 0), *product([1], [0, 4], [0, 8], [0, 16])],
)
def test_avsg_sparse_flash_attention(steps, extra_blocks, extra_tokens, extra_heads):
    """Check both persistent and reset caches with padded blocks and interleaved heads."""
    generator = torch.Generator().manual_seed(SEED)
    batch, heads, topk, context = 2, 64, 2048, 4096
    blocks = batch * context // BLOCK_SIZE
    full_table = torch.randperm(blocks, dtype=torch.int32, generator=generator).view(batch, -1).npu()
    q_seq = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    query = torch.randn(batch, heads, KV_DIM, dtype=torch.bfloat16, generator=generator).npu()
    query_rope = torch.randn(batch, heads, ROPE_DIM, dtype=torch.bfloat16, generator=generator).npu()

    def cache_view(tensor):
        pages = tensor.view(-1, BLOCK_SIZE + extra_tokens, 1 + extra_heads, tensor.shape[-1])
        return pages[extra_blocks:, :BLOCK_SIZE, 0]

    storage = make_caches(blocks + extra_blocks, (BLOCK_SIZE + extra_tokens) * (1 + extra_heads))
    full_rope, full_cache = map(cache_view, storage)
    reference_rope, reference_cache = full_rope.contiguous(), full_cache.contiguous()
    persistent = make_selection(batch, topk)
    reset = make_selection(batch, topk)

    def attention(rope, cache, table, indices, lengths):
        pages = cache.unsqueeze(2)
        return torch.ops._C_ascend.npu_sparse_flash_attention(
            query,
            pages,
            pages,
            indices,
            scale_value=0.0625,
            block_table=table,
            actual_seq_lengths_query=q_seq,
            actual_seq_lengths_kv=lengths,
            query_rope=query_rope,
            key_rope=rope.unsqueeze(2),
            layout_query="TND",
            layout_kv="PA_BSND",
        )[0]

    for step in range(steps):
        # One request needs -1 padding, the other has more tokens than selection slots.
        lengths = [257 + step, context - 128 + step]
        kv_seq = torch.tensor(lengths, dtype=torch.int32, device="npu")
        indices = torch.full((batch, 1, topk), -1, dtype=torch.int32)
        for row, length in enumerate(lengths):
            count = min(length, topk)
            indices[row, 0, :count] = torch.randperm(length, generator=generator, dtype=torch.int32)[:count]
        indices = indices.npu()
        expected = attention(reference_rope, reference_cache, full_table, indices, kv_seq)
        selected_lengths = kv_seq.clamp(max=topk)
        for reuse, (rope, cache, table, status) in ((True, persistent), (False, reset)):
            if not reuse:
                status.fill_(-1)
            slots = indices.clone()
            hits, _ = match_copy(rope, cache, table, status, slots, full_rope, full_cache, full_table, kv_seq, q_seq)
            if step == 1:
                assert (hits.cpu()[1] > 0) == reuse
            actual = attention(rope, cache, table, slots, selected_lengths)
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def test_avsg_packed_int8_sparse_flash_attention():
    """Preserve the bytes of embedded BF16 RoPE and FP32 scales in each INT8 row."""
    generator = torch.Generator().manual_seed(SEED)
    blocks, tile_size = 2, 128
    shape = (blocks, BLOCK_SIZE)
    latent = torch.randint(-16, 17, (*shape, KV_DIM), dtype=torch.int8, generator=generator)
    embedded_rope = torch.randn(*shape, ROPE_DIM, dtype=torch.bfloat16, generator=generator)
    scales = torch.empty(*shape, KV_DIM // tile_size, dtype=torch.float32).uniform_(0.01, 0.1, generator=generator)
    packed = torch.cat((latent, embedded_rope.view(torch.int8), scales.view(torch.int8)), dim=-1)
    full_cache = packed.npu()
    # The AVSG schema also takes a separate RoPE tensor, unused by packed attention.
    full_rope = torch.zeros(*shape, 1, dtype=torch.int8, device="npu")
    full_table = torch.tensor([[1, 0]], dtype=torch.int32, device="npu")
    q_seq = torch.tensor([1], dtype=torch.int32, device="npu")
    kv_seq = torch.tensor([blocks * BLOCK_SIZE], dtype=torch.int32, device="npu")
    query = torch.randn(1, 64, KV_DIM + ROPE_DIM, dtype=torch.bfloat16, generator=generator).npu()
    ids = torch.randperm(blocks * BLOCK_SIZE, generator=generator)[:BLOCK_SIZE]
    indices = ids.int().view(1, 1, -1).npu()

    def attention(cache, table, selected):
        pages = cache.unsqueeze(2)
        return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query,
            pages,
            pages,
            selected,
            scale_value=(KV_DIM + ROPE_DIM) ** -0.5,
            block_table=table,
            actual_seq_lengths_query=q_seq,
            actual_seq_lengths_kv=kv_seq.clamp(max=table.shape[1] * BLOCK_SIZE),
            layout_query="TND",
            layout_kv="PA_BSND",
            key_quant_mode=2,
            value_quant_mode=2,
            tile_size=tile_size,
            rope_head_dim=ROPE_DIM,
        )[0]

    expected = attention(full_cache, full_table, indices)
    assert expected.shape == (1, 64, KV_DIM)
    assert expected.dtype == torch.bfloat16
    assert torch.isfinite(expected).all()
    rope, cache, table, status = make_selection(1, BLOCK_SIZE, dtype=torch.int8, rope_dim=1, kv_dim=packed.shape[-1])
    match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq)
    expected_rows = packed.flip(0).flatten(0, 1)[ids]
    torch.testing.assert_close(cache.cpu()[0, indices.cpu().flatten().long()], expected_rows, rtol=0, atol=0)
    torch.testing.assert_close(attention(cache, table, indices), expected, rtol=1e-3, atol=1e-3)
