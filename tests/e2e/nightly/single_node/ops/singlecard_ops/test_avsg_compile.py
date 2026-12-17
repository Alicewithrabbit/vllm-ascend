# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

import runpy
from pathlib import Path

import pytest
import torch

import vllm_ascend

from .avsg_utils import BLOCK_SIZE, KV_DIM, ROPE_DIM, SEED, compile_match_copy, make_selection

pytestmark = pytest.mark.usefixtures("avsg_extension")


def test_avsg_copy_dynamic_single_op_recompile(tmp_path, monkeypatch):
    """Recompile the packaged Ascend C kernel using dynamic TBE descriptors."""
    build_config = pytest.importorskip("tbe.common.buildcfg").build_config
    op_context = pytest.importorskip("tbe.common.context.op_context")
    platform = pytest.importorskip("tbe.common.platform")
    platform.set_current_compile_soc_info(torch.npu.get_device_name(torch.npu.current_device()))

    vendor = Path(vllm_ascend.__file__).parent / "_cann_ops_custom/vendors/custom_transformer"
    entry = vendor / "op_impl/ai_core/tbe/custom_transformer_impl/dynamic/avsg_copy.py"
    monkeypatch.chdir(tmp_path)
    avsg_copy = runpy.run_path(str(entry))["avsg_copy"]

    def descriptor(shape, dtype="bfloat16"):
        return {"shape": shape, "ori_shape": shape, "format": "ND", "ori_format": "ND", "dtype": dtype}

    with op_context.OpContext("dynamic"), build_config():
        avsg_copy(
            descriptor([256, BLOCK_SIZE, ROPE_DIM]),
            descriptor([256, BLOCK_SIZE, KV_DIM]),
            descriptor([5957, BLOCK_SIZE, ROPE_DIM]),
            descriptor([5957, BLOCK_SIZE, KV_DIM]),
            descriptor([4], "int32"),
            descriptor([16, 1, 2048, 2], "int32"),
            descriptor([16, 1], "int32"),
            descriptor([256, BLOCK_SIZE, ROPE_DIM]),
            descriptor([256, BLOCK_SIZE, KV_DIM]),
            kernel_name="avsg_copy_dynamic_recompile",
        )


@torch.no_grad()
def test_avsg_copy_torchair_dynamic_compile():
    """Compile Match and Copy with strided KV and RoPE inputs."""
    compiled = compile_match_copy()
    full_blocks = 4
    capacity = 4 * BLOCK_SIZE
    generator = torch.Generator().manual_seed(SEED)

    def strided_cache(width, padding):
        shape = (full_blocks, BLOCK_SIZE, width + padding)
        return torch.randn(shape, dtype=torch.bfloat16, generator=generator).to("npu")[..., :width]

    rope, cache, table, status = make_selection(1, capacity)
    full_rope = strided_cache(ROPE_DIM, 8)
    full_cache = strided_cache(KV_DIM, 64)
    full_table = torch.arange(full_blocks, dtype=torch.int32, device="npu").view(1, full_blocks)
    kv_seq = torch.tensor([full_blocks * BLOCK_SIZE], dtype=torch.int32, device="npu")
    q_seq = torch.tensor([1], dtype=torch.int32, device="npu")

    # Keep the four active IDs and pad the vector input for the A2 kernel.
    indices = torch.full((1, 1, 1, 128), -1, dtype=torch.int32)
    indices[..., :4] = torch.arange(4, dtype=torch.int32)
    indices = indices.npu()
    compiled(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq)
    slots = indices.cpu().flatten()[:4]
    for selected, full in ((rope, full_rope), (cache, full_cache)):
        actual = selected.cpu().flatten(0, 1)[slots]
        torch.testing.assert_close(actual, full.cpu()[0, :4], rtol=0, atol=0)
