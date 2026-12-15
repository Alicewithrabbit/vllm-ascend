# AVSG cache matching and copying

AVSG uses a smaller selection cache to serve sparse attention from a full paged KV cache.
`npu_avsg_match` looks up selected tokens and produces a copy plan for cache misses.
`npu_avsg_copy` applies that plan to both KV and RoPE. Keep the selection cache, block
table and status together across steps. Reset status to `-1` when starting a fresh cache.

## Build and load

The standard vLLM Ascend build includes both operators on A2, A3 and A5.
To build just the CANN operator package, run the following from the repository root
in a configured CANN environment. Replace `ascend910b` with `ascend910_93` or
`ascend950` for A3 or A5. Either operator can also be selected individually.

```bash
cd csrc
bash build.sh --pkg --ops=avsg_match,avsg_copy --soc=ascend910b
```

The PyTorch entry points require the matching `vllm_ascend_C` extension and the installed
custom operator package. Use the standard vLLM Ascend build for end-to-end testing.
No separate `custom_ops` Python package is required.

## PyTorch interface

The following example assumes the tables, indices, sequence lengths and caches are
already on the NPU. It selects individual tokens with 128-token KV blocks.

```python
import torch

from vllm_ascend.utils import enable_custom_op

if not enable_custom_op():
    raise RuntimeError("The Ascend extension is unavailable")

ops = torch.ops._C_ascend
selection_kv_actual_seq, mapping, count = ops.npu_avsg_match(
    selection_kv_block_table,
    selection_kv_block_status,
    selection_topk_indices,
    full_kv_block_table,
    full_kv_actual_seq,
    full_q_actual_seq,
    selection_topk_block_size=1,
    kv_block_size=128,
)
ops.npu_avsg_copy(
    selection_k_rope,
    selection_kv_cache,
    full_k_rope,
    full_kv_cache,
    full_q_actual_seq,
    mapping,
    count,
)
```

### Match

All tensor inputs and outputs are `int32`. The first three inputs are mutable.

| Input | Shape and meaning |
| --- | --- |
| `selection_kv_block_table` | `[B, S]` selection block IDs for each request |
| `selection_kv_block_status` | `[B, 2 * capacity]` persistent state, where `capacity = S * kv_block_size` is a power of two |
| `selection_topk_indices` | `[T, 1, K]` or `[B, Q, 1, K]` logical indices rewritten as selection slots. Padding stays `-1` |
| `full_kv_block_table` | `[B, F]` full-cache block IDs |
| `full_kv_actual_seq` | `[B]` per-request KV lengths |
| `full_q_actual_seq` | `[B]` cumulative query lengths, for example `[1, 3]` for two requests with one and two queries |

Keyword-only arguments default to `selection_topk_block_size=64` and `kv_block_size=128`.
The KV block size must be a power of two and a multiple of the selection block size.
For `K > 32`, set `selection_topk_block_size=1`. The maximum K is 2048.

Match returns the per-request reuse counts, the copy mapping and the number of valid
mapping entries per query and head. For indices shaped `[..., K]`, the mapping has
shape `[..., ceil(K / 4) * 4, 2]` and the count has shape `[...]`. Pass both directly
to Copy. Only the first `count` pairs of each row are valid.

### Match with resident pages

The default `npu_avsg_match` schema and the original ACLNN symbols are unchanged.
Use the `npu_avsg_match.resident` overload when pages can be resident in HBM.
It supplies four additional tensors and the attention stride to `aclnnAvsgMatchV2`.
At the ACLNN level, pass all four together or omit them all with stride zero
for the original behavior.
It filters each query's TopK by its causal limit, resolves resident rows, and
matches the remaining tokens against Hot. It retains the order and duplicates
of valid indices, packs them into `selected`, and fills the unused tail with `-1`.
Run it once per index group. Layers sharing the plan must use the same page IDs
and attention stride. Call Copy for each layer with its own KV and RoPE views.
For contiguous Hot pages, set `attention_block_stride` to `kv_block_size`.
Interleaved Hot pages also require [strided Copy](https://github.com/CConory/vllm-ascend/pull/5).

```python
ends, mapping, counts = ops.npu_avsg_match.resident(
    hot_table, status, selected, source_table, kv_lengths, query_ends,
    logical_indices, resident_table, request_state, valid_rows,
    attention_block_stride, kv_block_size,
)
ops.npu_avsg_copy(
    selection_k_rope, selection_kv_cache, full_k_rope, full_kv_cache,
    ends, mapping, counts,
)
```

All tensors are INT32 on the same device. Let `B` be the batch size, `T` the
number of query rows including graph padding, `P` the KV block size, and
`S = H * P` the number of logical Hot slots per request.

| Argument | Layout and meaning |
| --- | --- |
| `hot_table`, `source_table` | `[B, H]` and `[B, F]` page IDs indexed by batch row |
| `status` | Contiguous `[N, 2 * S]` logical hash per group. Provide at least as many rows as the Resident table |
| `selected` | Contiguous `[T, 1, K]` output of physical attention rows |
| `kv_lengths`, `query_ends` | `[B]` KV lengths including current queries and nondecreasing cumulative query ends |
| `logical_indices` | `[T, K]` logical token positions. Negative positions are invalid |
| `resident_table` | Indexed by request state and logical page. Nonpositive page IDs indicate no resident copy |
| `request_state` | Maps each batch row to a stable row of both `resident_table` and `status`. Use distinct IDs for active requests and `-1` for padding |
| `valid_rows` | One element containing the number of real query rows |

Page tables and logical indices may have a larger row stride with contiguous columns.
Keep the length and state vectors contiguous. Use powers of two for `P`
and `S`, with `S <= 32768`. Use up to four queries per request, `K` a multiple
of 64 up to 2048 that divides `S`, and enough slots for all queries in a request.
`F * P` must fit in 24 bits. The page tables, per-core state and scratch
must fit in the unified buffer, including space for the 8,192-slot fallback
when sharding is active.

For 8,192 slots and above, Match partitions the persistent token-to-slot hash
by the capacity of the status tensor. Keep this capacity fixed across graph
sizes. If a shard cannot hold all the rows needed in one step, only that request
switches to a single 8,192-slot table until its state is reset. This can reduce
the usable capacity of a larger Hot cache.

Initialize all hash rows to `-1`, including after upgrading from an earlier
status layout. Before reusing a state ID, clear its row in every group,
including on resume with the same page IDs. Also clear it before
replaying an earlier prefix or replacing bound pages without preserving their
contents. Batch reordering, appending pages and normal speculative rejection
preserve the row. The operator does not track page ownership.

Pass the returned `ends` to Copy. Three real requests with four queries each in a
four-request graph produce `[4, 8, 12, 12]`. Copy uses logical rows in `mapping`.
Attention uses `selected` with `attention_block_stride >= P` measured in rows.
For page 3, row 7, `P = 128` and stride 536, Copy receives 391 and attention
receives 1615. After a speculative rejection, write the replacement KV before
reading the affected rows.

### Copy and functional variants

Copy updates `selection_k_rope` and `selection_kv_cache` in place and returns `None`.
Caches use `[blocks, kv_block_size, channels]` and a common FP16, BF16 or INT8 dtype.
Full and selection caches must agree on block size and on each corresponding channel
width. RoPE supports up to 64 channels and KV up to 1024.

- `npu_avsg_match_functional` returns the three Match results followed by updated
  copies of the table, status and indices in that order.
- `npu_avsg_copy_functional` returns updated RoPE and KV cache copies in that order.

Both functional variants leave the original tensors unchanged. All schemas have
Meta kernels. The default Match and Copy support PyTorch Functionalize.

## Validation

Run the [single-card tests](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py)
from the repository root on a supported NPU.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py
```
