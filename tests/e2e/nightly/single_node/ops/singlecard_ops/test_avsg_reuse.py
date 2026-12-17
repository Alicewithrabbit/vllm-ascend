# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""AVSG reuse counts and copy plans for large batches and changing top-k selections."""

import numpy as np
import pytest
import torch

from .avsg_utils import BLOCK_SIZE, make_caches, make_selection, make_selection_metadata, match_copy

pytestmark = pytest.mark.usefixtures("avsg_extension")

TOPK = 2048
CAPACITY = 8192


def _sequence_inputs(batch, context):
    # Requests share a read-only prefix but have independent selection caches.
    full_table = torch.arange(context // BLOCK_SIZE, dtype=torch.int32, device="npu").repeat(batch, 1)
    kv_seq = torch.full((batch,), context, dtype=torch.int32, device="npu")
    q_seq = torch.arange(1, batch + 1, dtype=torch.int32, device="npu")
    return full_table, kv_seq, q_seq


@pytest.mark.parametrize("batch", [16, 32, 64, 96])
@pytest.mark.parametrize("queries", [1, 3])
@pytest.mark.parametrize("reuse_rate", [0.0, 0.5, 1.0])
def test_avsg_reused_num_per_request(batch, queries, reuse_rate):
    table, status = make_selection_metadata(batch, CAPACITY)
    full_table, kv_seq, q_seq = _sequence_inputs(batch, 16384)
    generator = torch.Generator().manual_seed(42)
    ids = torch.randperm(4096, generator=generator, dtype=torch.int32)[:TOPK]
    # Prime the requested fraction with Match so we do not depend on the internal hash encoding.
    kept = int(TOPK * reuse_rate)
    prefix = torch.full((batch, 1, 1, TOPK), -1, dtype=torch.int32)
    prefix[..., :kept] = ids[:kept]
    match = torch.ops._C_ascend.npu_avsg_match
    match(
        table,
        status,
        prefix.to("npu"),
        full_table,
        kv_seq,
        q_seq,
        selection_topk_block_size=1,
        kv_block_size=BLOCK_SIZE,
    )

    indices = ids.repeat(batch, queries, 1, 1).to("npu")
    reused, _, count = match(
        table,
        status,
        indices,
        full_table,
        kv_seq,
        q_seq * queries,
        selection_topk_block_size=1,
        kv_block_size=BLOCK_SIZE,
    )
    # Subsequent MTP queries see the first query's insertions. Allow 1.5% for collisions.
    hits = reused.cpu()
    expected = torch.full_like(hits, kept + (queries - 1) * TOPK)
    torch.testing.assert_close(hits, expected, rtol=0, atol=0.015 * queries * TOPK)
    assert torch.all(hits + count.cpu().sum(dim=(1, 2)) == queries * TOPK)


def test_avsg_b96_mtp_stage_two_ub():
    """Uneven miss counts for three identical queries used to overflow the Copy unified buffer."""
    batch, queries, context = 96, 3, 32768
    rope, cache, table, status = make_selection(batch, CAPACITY)
    full_rope, full_cache = make_caches(context // BLOCK_SIZE)
    full_table, kv_seq, q_seq = _sequence_inputs(batch, context)
    # Preserve the original per-request seeds and flattened MTP layout.
    ids = torch.stack(
        [torch.randperm(context, generator=torch.Generator().manual_seed(i))[:TOPK] for i in range(batch)]
    )
    original = ids[:, None, :].expand(batch, queries, TOPK)
    indices = original.reshape(batch * queries, 1, 1, TOPK).to(device="npu", dtype=torch.int32)
    reused, count = match_copy(
        rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq * queries
    )

    misses = count.cpu().view(batch, queries)
    assert torch.all(misses[:, 0] == TOPK)
    assert torch.all(misses[:, 1:] < TOPK)
    assert torch.all(reused.cpu() + misses.sum(dim=1) == queries * TOPK)
    # Check one channel of every copy without moving the entire B96 cache to the host.
    slots = indices.cpu().long().view(batch, -1)
    physical = table.cpu().gather(1, slots // BLOCK_SIZE) * BLOCK_SIZE + slots % BLOCK_SIZE
    for selected, full in ((rope, full_rope), (cache, full_cache)):
        actual = selected[..., 0].contiguous().cpu().flatten()[physical]
        expected = full[..., 0].contiguous().cpu().flatten()[original]
        torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)


def _evolving_indices(context, steps, kept):
    """Keep a fixed overlap with the previous step and introduce only unseen IDs."""
    rng = np.random.default_rng(2000)
    unseen = np.ones(context, dtype=np.bool_)
    rows = np.empty((steps, TOPK), dtype=np.int32)
    rows[0] = rng.choice(context, size=TOPK, replace=False)
    unseen[rows[0]] = False
    for step in range(1, steps):
        row = rows[step]
        row[:kept] = rng.choice(rows[step - 1], size=kept, replace=False)
        row[kept:] = rng.choice(np.flatnonzero(unseen), size=TOPK - kept, replace=False)
        unseen[row[kept:]] = False
        rng.shuffle(row)
    return rows


def test_avsg_dynamic_topk_reuse():
    """Changing 10% of IDs each step must not cause sustained loss of reachable cache entries."""
    context, steps, kept = 65536, 80, 1843
    rope, cache, table, status = make_selection(1, CAPACITY)
    full_rope, full_cache = make_caches(context // BLOCK_SIZE)
    full_table, kv_seq, q_seq = _sequence_inputs(1, context)
    rows = torch.from_numpy(_evolving_indices(context, steps, kept)).to("npu").view(steps, 1, 1, 1, TOPK)
    hits = []
    for indices in rows:
        reused, _ = match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq)
        hits.append(reused)

    ratios = torch.cat(hits).cpu().numpy() / TOPK
    assert ratios[0] == 0
    assert np.all(ratios[1:] <= kept / TOPK)
    middle_mean = ratios[8:24].mean()
    tail_mean = ratios[-16:].mean()
    assert tail_mean >= kept / TOPK - 0.03
    assert middle_mean - tail_mean <= 0.02
