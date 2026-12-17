# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Inputs and the in-place Match/Copy path shared by AVSG operator tests."""

import pytest
import torch

BLOCK_SIZE = 128
KV_DIM = 512
ROPE_DIM = 64
SEED = 42


def make_selection_metadata(batch, capacity, block_size=BLOCK_SIZE):
    blocks = batch * (capacity // block_size)
    table = torch.arange(blocks, dtype=torch.int32, device="npu").view(batch, -1)
    status = torch.full((batch, capacity * 2), -1, dtype=torch.int32, device="npu")
    return table, status


def make_selection(batch, capacity, block_size=BLOCK_SIZE, dtype=torch.bfloat16, rope_dim=ROPE_DIM, kv_dim=KV_DIM):
    table, status = make_selection_metadata(batch, capacity, block_size)
    rope = torch.zeros((table.numel(), block_size, rope_dim), dtype=dtype, device="npu")
    cache = torch.zeros((table.numel(), block_size, kv_dim), dtype=dtype, device="npu")
    return rope, cache, table, status


def make_caches(num_blocks, block_size=BLOCK_SIZE, dtype=torch.bfloat16, rope_dim=ROPE_DIM):
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    shape = (num_blocks, block_size)
    rope = torch.randn((*shape, rope_dim), dtype=dtype, device="cpu", generator=generator)
    cache = torch.randn((*shape, KV_DIM), dtype=dtype, device="cpu", generator=generator)
    return rope.to("npu"), cache.to("npu")


def match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq):
    seq, mapping, count = torch.ops._C_ascend.npu_avsg_match(
        table,
        status,
        indices,
        full_table,
        kv_seq,
        q_seq,
        selection_topk_block_size=1,
        kv_block_size=full_cache.shape[1],
    )
    torch.ops._C_ascend.npu_avsg_copy(rope, cache, full_rope, full_cache, q_seq, mapping, count)
    return seq, count


def compile_match_copy():
    torchair = pytest.importorskip("torchair")
    config = torchair.CompilerConfig()
    # Use vLLM Ascend's ACL graph mode for the registered PyTorch operators.
    config.mode = "reduce-overhead"
    config.experimental_config.keep_inference_input_mutations = True
    backend = torchair.get_npu_backend(compiler_config=config)
    return torch.compile(match_copy, backend=backend, dynamic=True, fullgraph=True)
