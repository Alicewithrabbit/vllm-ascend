# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_utils import match_copy


class TestAvsgGatherSelection(unittest.TestCase):
    def test_gather_selection_basic_call(self):
        """Match receives only metadata. Copy applies its plan to the selection tensors."""
        table = torch.arange(4, dtype=torch.int32).view(2, 2)
        status = torch.full((2, 8), -1, dtype=torch.int32)
        indices = torch.tensor([[4, 0, 1, 2], [7, 5, 2, 1]], dtype=torch.int32).view(2, 1, 1, 4)
        full_table = torch.arange(8, dtype=torch.int32).view(2, 4)
        kv_seq = torch.tensor([8, 8], dtype=torch.int32)
        q_seq = torch.tensor([1, 2], dtype=torch.int32)
        full_cache = torch.randn(8, 2, 8, dtype=torch.bfloat16)
        full_rope = torch.zeros(8, 2, 1, dtype=torch.bfloat16)
        cache = torch.zeros(4, 2, 8, dtype=torch.bfloat16)
        rope = torch.zeros(4, 2, 1, dtype=torch.bfloat16)
        src = torch.tensor([4, 0, 1, 2, 15, 13, 10, 9], dtype=torch.int32)
        mapping = torch.stack((src, torch.arange(8, dtype=torch.int32)), dim=1).view(2, 1, 1, 4, 2)
        count = torch.full((2, 1, 1), 4, dtype=torch.int32)

        def copy_rows(rope, cache, full_rope, full_cache, q_seq, pairs, counts):
            for row, n in zip(pairs.view(2, 4, 2), counts.flatten()):
                src, dst = row[:n].unbind(1)
                cache.flatten(0, 1)[dst] = full_cache.flatten(0, 1)[src]

        ops = torch.ops._C_ascend
        with (
            patch.object(ops, "npu_avsg_match", create=True) as match,
            patch.object(ops, "npu_avsg_copy", copy_rows, create=True),
        ):
            match.return_value = (torch.zeros(2, dtype=torch.int32), mapping, count)
            match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq)

        expected = full_cache.view(2, 8, 8)[torch.arange(2)[:, None], indices.view(2, 4)]
        torch.testing.assert_close(cache.view(2, 4, 8), expected)
        match.assert_called_once_with(
            table, status, indices, full_table, kv_seq, q_seq, selection_topk_block_size=1, kv_block_size=2
        )


class TestAvsgCopyTiling(unittest.TestCase):
    def test_dynamic_recompile_field_types(self):
        # TBE's dynamic recompilation path cannot encode bool tiling fields.
        root = Path(__file__).resolve().parents[3]
        header = root / "csrc/attention/avsg/avsg_copy/op_host/avsg_copy_tiling.h"
        source = header.read_text(encoding="utf-8")
        self.assertNotRegex(source, r"(?m)^\s*TILING_DATA_FIELD_DEF\s*\(\s*bool\s*,")
        self.assertRegex(source, r"(?m)^\s*TILING_DATA_FIELD_DEF\s*\(\s*int32_t\s*,\s*hasKRope\s*\)")
