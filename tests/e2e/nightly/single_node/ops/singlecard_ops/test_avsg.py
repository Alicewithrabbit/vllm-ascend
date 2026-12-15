# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Exercise the AVSG C++ extension with a CPU reference for paged KV and RoPE."""

import numpy as np
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def avsg_extension():
    if not torch.npu.is_available() or get_ascend_device_type() == AscendDeviceType._310P:
        pytest.skip("AVSG requires A2, A3 or A5")
    assert enable_custom_op(), "AVSG requires the compiled Ascend extension"


STEPS = 128
BLOCK_SIZE = 128
TOPK = 512
STATE_SIZE = 4096
KV_DIM = 512
ROPE_DIM = 64
SEED = 42


def random_step_indices(rng, initial_kv_lengths, q_lengths, steps=STEPS):
    """Generate all steps up front; -1 denotes unused topk positions."""
    cumulative_q = np.cumsum(q_lengths, dtype=np.int32)
    indices = np.full((steps, int(cumulative_q[-1]), 1, TOPK), -1, dtype=np.int32)
    kv_lengths = initial_kv_lengths[None, :] + np.arange(steps, dtype=np.int32)[:, None]
    for step in range(steps):
        row = 0
        for batch, q_length in enumerate(q_lengths):
            for query in range(int(q_length)):
                # Earlier queries in an MTP group cannot see later KV tokens.
                visible_kv = int(kv_lengths[step, batch] - q_length + query + 1)
                count = min(TOPK - (step + row) % 5, visible_kv)
                indices[step, row, 0, :count] = rng.choice(visible_kv, count, replace=False)
                row += 1
    return indices, kv_lengths, cumulative_q


def gather_paged_kv(cache, block_table, indices, q_lengths, valid_mask):
    """Gather in original TND/topk order, independently of match's hash state."""
    block_size = cache.shape[1]
    token_ids = indices[:, 0, :].astype(np.int64)
    mask = valid_mask[:, 0, :]
    batch_ids = np.repeat(np.arange(len(q_lengths)), q_lengths)
    rows = np.broadcast_to(batch_ids[:, None], token_ids.shape)[mask]
    tokens = token_ids[mask]
    block_ids = block_table[rows, tokens // block_size].astype(np.int64)
    physical_tokens = block_ids * block_size + tokens % block_size
    return cache.reshape(-1, cache.shape[-1])[physical_tokens].copy()


def to_npu(array, dtype=None, swapped=False):
    tensor = torch.from_numpy(array.copy()).to(device="npu", dtype=dtype)
    if not swapped:
        return tensor
    offloaded = torch_npu.empty_with_swapped_memory(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    offloaded.copy_(tensor)
    return offloaded


def _match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq):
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


@pytest.mark.parametrize("shape", [(3, 1, 31), (2, 2, 1, 32)])
def test_avsg_meta(shape):
    ops = torch.ops._C_ascend
    with torch.device("meta"):
        table = torch.empty((2, 32), dtype=torch.int32)
        status = torch.empty((2, STATE_SIZE * 2), dtype=torch.int32)
        indices = torch.empty(shape, dtype=torch.int32)
        seq = torch.empty(2, dtype=torch.int32)
        args = (table, status, indices, table, seq, seq)
        outputs = ops.npu_avsg_match(*args)
        assert [t.shape for t in outputs] == [(2,), (*shape[:-1], 32, 2), shape[:-1]]
        functional = ops.npu_avsg_match_functional(*args)
        assert [t.shape for t in functional] == [t.shape for t in (*outputs, *args[:3])]
        assert all(t.is_meta and t.dtype == torch.int32 for t in (*outputs, *functional))
        rope = torch.empty((64, BLOCK_SIZE, ROPE_DIM), dtype=torch.bfloat16)
        cache = torch.empty((64, BLOCK_SIZE, KV_DIM), dtype=torch.bfloat16)
        copy_args = (rope, cache, rope, cache, seq, *outputs[1:])
        assert ops.npu_avsg_copy(*copy_args) is None
        new_rope, new_cache = ops.npu_avsg_copy_functional(*copy_args)
        assert new_rope.shape == rope.shape and new_cache.shape == cache.shape
        assert new_rope.dtype == new_cache.dtype == torch.bfloat16


def test_avsg_resident_meta():
    with torch.device("meta"):
        rows, topk = 16, 128
        hot = torch.empty((4, 4), dtype=torch.int32)
        status = torch.empty((4, 2 * 512), dtype=torch.int32)
        selected = torch.empty((rows, 1, topk), dtype=torch.int32)
        table = torch.empty((4, 65), dtype=torch.int32)
        seq = torch.empty(4, dtype=torch.int32)
        logical = torch.empty((rows, topk), dtype=torch.int32)
        outputs = torch.ops._C_ascend.npu_avsg_match(
            hot, status, selected, table, seq, seq, logical, table, seq, seq[:1], 536, BLOCK_SIZE
        )
        assert [t.shape for t in outputs] == [(4,), (rows, 1, topk, 2), (rows, 1)]
        assert all(t.is_meta and t.dtype == torch.int32 for t in outputs)


@pytest.mark.parametrize("batch,slots", [(1, 8192), (32, 8192), (1, 16384), (1, 32768)])
def test_avsg_reuse_after_topk_permutation(batch, slots):
    """A fitting working set must survive collisions and changes in TopK order."""
    block, topk, queries, cols = 128, 2048, 4, 1024
    rows, pages = batch * queries, slots // block
    opts = {"device": "npu", "dtype": torch.int32}
    source = torch.arange(1, batch * cols + 1, **opts).view(batch, cols)
    hot = torch.arange(1, batch * pages + 1, **opts).view(batch, pages)
    resident = torch.zeros_like(source)
    state = torch.arange(batch, **opts)
    status = torch.full((batch, 2 * slots), -1, **opts)
    ends = torch.arange(queries, rows + 1, queries, **opts)
    lengths = torch.full_like(ends, cols * block)
    selected = torch.empty((rows, 1, topk), **opts)
    if batch == 1:
        # Four disjoint queries fill 8K and can overflow a single shard.
        order = torch.randperm(cols * block - queries, generator=torch.Generator().manual_seed(SEED))
        tokens = order[: rows * topk].view(rows, topk)
    else:
        # Sixteen distinct tokens share each of the original low-bit bucket indices.
        i = torch.arange(topk)
        tokens = (i % block + (i // block) * slots).repeat(rows, 1)
    cache = torch.full(((batch * pages + 1) * block,), -1, dtype=torch.int64)
    for step in range(2):
        logical = tokens.roll(step * 17, dims=1)
        _, pairs, counts = torch.ops._C_ascend.npu_avsg_match.resident(
            hot, status, selected, source, lengths, ends, logical.to(**opts), resident, state, ends[-1:], block, block
        )
        valid = torch.arange(topk) < counts.cpu().view(rows, 1)
        src, dst = pairs.cpu().view(rows, topk, 2)[valid].long().unbind(1)
        assert counts.sum().item() == len(dst) == (0 if step else batch * tokens.unique().numel())
        assert dst.unique().numel() == len(dst) and (dst >= block).all()
        cache[dst] = src
        expected = logical + (torch.arange(rows)[:, None] // queries * cols + 1) * block
        positions = selected.cpu().view(rows, topk).long()
        assert (positions >= block).all()
        assert torch.equal(cache[positions], expected)


@pytest.mark.parametrize("pitch", [128, 256, 536])
def test_avsg_decode_mtp_replay(pitch):
    batch, queries, topk = 4, 4, 128
    block, slots, channels = 128, 512, 656
    rows, pages, cols = batch * queries, slots // block, 65
    options = {"device": "npu", "dtype": torch.int32}
    state = torch.tensor([2, 0, 1, -1], **options)
    valid = torch.tensor([12], **options)
    ends = torch.arange(queries, rows + 1, queries, **options)
    lengths = torch.full_like(ends, 132)
    # Use padded row views with nonzero storage offsets. Only the first two source columns are in use.
    source = torch.ones((batch, cols + 3), **options)[:, 1 : 1 + cols]
    source[:, :2] = torch.arange(1, 9, **options).view(batch, 2)
    hot = torch.zeros((batch, pages + 1), **options)[:, 1 : 1 + pages]
    hot.copy_(torch.arange(1, batch * pages + 1, **options).view(batch, pages))
    resident = torch.zeros((batch, cols + 1), **options)[:, 1 : 1 + cols]
    resident[2, 1] = batch * pages + 1
    status = torch.full((batch, 2 * slots), -1, **options)
    logical = torch.full((rows, topk + 7), -1, **options)[:, 2 : 2 + topk]
    logical[:, :7] = torch.tensor([5, -1, 131, 17, 128, 5, 129], **options)
    selected = torch.empty((rows, 1, topk), **options)
    gen = torch.Generator().manual_seed(39)
    main = torch.randint(-120, 121, (10, block, channels), generator=gen, dtype=torch.int8).npu()
    # Copy consumes logical rows. Check the independent attention stride in selected.
    cache = torch.full((batch * pages + 2, block, channels), 123, dtype=torch.int8, device="npu")
    cache[-1].copy_(main[2])

    def step():
        effective, mapping, counts = torch.ops._C_ascend.npu_avsg_match.resident(
            hot, status, selected, source, lengths, ends, logical, resident, state, valid, pitch, block
        )
        torch.ops._C_ascend.npu_avsg_copy(cache[:, :, :0], cache, main[:, :, :0], main, effective, mapping, counts)
        return effective, counts

    step()
    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        effective, counts = step()
    status.fill_(-1)

    def check():
        graph.replay()
        assert effective.tolist() == [4, 8, 12, 12]
        assert torch.all(counts[12:] == 0).item()
        table, src, sid, local = hot.tolist(), source.tolist(), state.tolist(), resident.tolist()
        expected = torch.full((rows, topk), -1, dtype=torch.int32)
        reference = main.cpu()
        actual = cache.cpu()
        lengths_cpu = lengths.tolist()
        for q, indices in enumerate(logical.tolist()[:12]):
            b, j = divmod(q, queries)
            cursor = 0
            for token in indices:
                if token < 0 or token >= lengths_cpu[b] - queries + j + 1:
                    continue
                col, offset = divmod(token, block)
                # For this short history AVSG uses token IDs as logical slots.
                page = local[sid[b]][col] or table[b][col]
                expected[q, cursor] = page * pitch + offset
                assert torch.equal(actual[page, offset], reference[src[b][col], offset])
                cursor += 1
        assert torch.equal(selected[:, 0].cpu(), expected)
        assert torch.all(actual[0] == 123).item()
        assert torch.equal(actual[-1], reference[2])

    check()
    # Reject the three tentative tokens and overwrite position 129.
    lengths.add_(1)
    main[4, 1].fill_(122)
    check()
    # Notify Match by resetting the two affected state rows before replacing
    # a Source or Hot page. Batch rows 1 and 2 belong to states 0 and 1.
    lengths.add_(1)
    status[:2].fill_(-1)
    source[1, 0] = 9
    hot[2, 0] = hot[3, 0]
    check()
    lengths.add_(1)
    main[9, 5].fill_(121)
    status[0].fill_(-1)  # A new request reuses the same physical pages.
    check()


def test_avsg_decode_resident_eviction():
    # The first query is beyond the Hot capacity. Check by the actual
    # returned slot rather than assuming a particular eviction policy.
    block, pitch, width, channels = 128, 536, 128, 656
    opts = {"device": "npu", "dtype": torch.int32}
    src = torch.tensor([[3, 1, 5, 2, 4, 6]], **opts)
    hot = torch.tensor([[4, 2, 1, 3]], **opts)
    status = torch.full((1, 2 * 512), -1, **opts)
    logical = torch.full((4, width), -1, **opts)
    logical[:, :10] = torch.tensor([2, 641, 129, -7, 278, 642, 278, 640, 643, 602], **opts)
    physical = torch.empty((4, 1, width), **opts)
    resident = torch.zeros_like(src)
    resident[0, 1] = 5
    owner = torch.zeros(1, **opts)
    length = torch.tensor([644], **opts)
    ends = torch.tensor([4], **opts)
    main = torch.randint(
        -90, 90, (7, block, channels), generator=torch.Generator().manual_seed(71), dtype=torch.int8
    ).npu()
    cache = torch.full((6, block, channels), 123, dtype=torch.int8, device="npu")
    cache[5].copy_(main[1])

    def check():
        result = torch.ops._C_ascend.npu_avsg_match.resident(
            hot, status, physical, src, length, ends, logical, resident, owner, ends, pitch, block
        )
        torch.ops._C_ascend.npu_avsg_copy(cache[:, :, :0], cache, main[:, :, :0], main, *result)
        actual, reference = cache.cpu(), main.cpu()
        rows, source, local = physical[:, 0].tolist(), src[0].tolist(), resident[0].tolist()
        kv_length = length.item()
        for q, tokens in enumerate(logical.tolist()):
            expected = [i for i in tokens if 0 <= i < kv_length - 3 + q]
            assert rows[q][len(expected) :] == [-1] * (width - len(expected))
            for token, index in zip(expected, rows[q]):
                page, offset = divmod(token, block)
                dst, pos = divmod(index, pitch)
                assert 0 < dst <= 5 and pos < block
                assert (dst == 5) == (local[page] == 5)
                assert torch.equal(reference[source[page], offset], actual[dst, pos])
        assert torch.equal(actual[5], reference[1])
        assert torch.all(actual[0] == 123).item()

    check()
    # Reject the speculative tail. A newly nonresident page must now use Hot.
    length.add_(1)
    main[6, 1].fill_(122)
    resident.zero_()
    check()
    # An APC hit can map an unchanged logical page back to Resident.
    length.add_(1)
    resident[0, 1] = 5
    check()


@pytest.mark.parametrize(
    "dtype,block_size,max_seq_len,mode,offload",
    [
        (torch.float16, 128, 8192, "eager", False),
        (torch.float16, 256, 8192, "eager", True),
        (torch.float16, 128, 16384, "eager", True),
        (torch.bfloat16, 128, 8192, "functionalize", False),
        (torch.bfloat16, 128, 8192, "functional", True),
    ],
)
@torch.no_grad()
def test_avsg_multistep(dtype, block_size, max_seq_len, mode, offload):
    if offload and not hasattr(torch_npu, "empty_with_swapped_memory"):
        pytest.skip("torch_npu does not provide swapped memory")
    rng = np.random.default_rng(SEED)
    q_lengths = np.array([1, 2], dtype=np.int32)
    batch = len(q_lengths)
    initial_lengths = np.full(batch, max_seq_len - STEPS, dtype=np.int32)
    all_indices, kv_lengths, cumulative_q = random_step_indices(rng, initial_lengths, q_lengths)
    # The second step must reuse the first request's cached tokens.
    all_indices[1, 0] = all_indices[0, 0]
    full_blocks = batch * max_seq_len // block_size
    selected_blocks = batch * STATE_SIZE // block_size
    full_table = rng.permutation(full_blocks).astype(np.int32).reshape(batch, -1)
    full_table_npu = to_npu(full_table)
    table = to_npu(rng.permutation(selected_blocks).astype(np.int32).reshape(batch, -1))
    status = torch.full((batch, STATE_SIZE * 2), -1, dtype=torch.int32, device="npu")
    q_seq = to_npu(cumulative_q)

    # These values are represented exactly in both FP16 and BF16.
    full_kv = rng.integers(-128, 128, (full_blocks, block_size, KV_DIM), dtype=np.int16).astype(np.float16) / 16
    full_rope = rng.integers(-128, 128, (full_blocks, block_size, ROPE_DIM), dtype=np.int16).astype(np.float16) / 16
    full_kv_npu = to_npu(full_kv, dtype, swapped=offload)
    full_rope_npu = to_npu(full_rope, dtype, swapped=offload)
    cache = torch.zeros((selected_blocks, block_size, KV_DIM), dtype=dtype, device="npu")
    rope = torch.zeros((selected_blocks, block_size, ROPE_DIM), dtype=dtype, device="npu")
    run = torch.func.functionalize(_match_copy) if mode == "functionalize" else _match_copy
    ops = torch.ops._C_ascend

    for step, (original, lengths) in enumerate(zip(all_indices, kv_lengths)):
        indices = to_npu(original)
        kv_seq = to_npu(lengths)
        if mode == "functional":
            if step == 0:
                inputs = (table, status, indices, rope, cache)
                before = [t.clone() for t in inputs]
            seq, mapping, count, table, status, indices = ops.npu_avsg_match_functional(
                table,
                status,
                indices,
                full_table_npu,
                kv_seq,
                q_seq,
                selection_topk_block_size=1,
                kv_block_size=block_size,
            )
            rope, cache = ops.npu_avsg_copy_functional(rope, cache, full_rope_npu, full_kv_npu, q_seq, mapping, count)
            if step == 0:
                for old, snapshot, new in zip(inputs, before, (table, status, indices, rope, cache)):
                    torch.testing.assert_close(old, snapshot, rtol=0, atol=0)
                    assert old.data_ptr() != new.data_ptr()
        else:
            seq, count = run(
                rope, cache, table, status, indices, full_rope_npu, full_kv_npu, full_table_npu, kv_seq, q_seq
            )

        slots = indices.cpu().numpy()
        physical_table = table.cpu().numpy()
        valid = original >= 0
        misses = count.cpu().numpy().reshape(-1)
        hits = seq.cpu().numpy()
        copies_per_batch = np.add.reduceat(misses, [0, q_lengths[0]])
        valid_per_batch = np.add.reduceat(valid.sum(axis=(1, 2)), [0, q_lengths[0]])
        np.testing.assert_array_equal(hits + copies_per_batch, valid_per_batch)
        if step == 1:
            assert hits[0] > 0
        assert np.all((slots[valid] >= 0) & (slots[valid] < STATE_SIZE)), step
        assert np.all(slots[~valid] == -1), step
        assert np.all((physical_table >= 0) & (physical_table < selected_blocks)), step
        # Compare immediately, before the next call can evict or reuse these slots.
        for name, selected, full in (("KV", cache, full_kv), ("RoPE", rope, full_rope)):
            actual = gather_paged_kv(selected.cpu().float().numpy(), physical_table, slots, q_lengths, valid)
            expected = gather_paged_kv(full, full_table, original, q_lengths, valid)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name} mismatch at step {step}")
