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

### Match with Resident pages

Pass `resident_table` to resolve physical attention rows in place. Without it,
Match keeps returning logical Hot slots in `selection_topk_indices`.

```python
reuse, mapping, counts = ops.npu_avsg_match(
    hot_table, status, indices, source_table, kv_lengths, query_ends,
    selection_topk_block_size=1, kv_block_size=128, resident_table=resident_table,
)
ops.npu_avsg_copy(
    selection_k_rope, selection_kv_cache, full_k_rope, full_kv_cache,
    query_ends, mapping, counts,
)
```

- The three page tables and the hash state use the same batch order. The
  `int32` Resident table has at least `B` rows and one column per tracked
  logical page. Page IDs within a row must be contiguous. A missing column
  or a nonpositive Resident page ID falls through to Hot. Hot page 0 is valid.
- Both caches use a physical page pitch of `kv_block_size` rows. The hash
  keeps logical slots. Only attention sees physical rows. The first return
  value counts Hot hits per request, excluding Resident rows.
- Use contiguous state, lengths and indices. Initialize state to `-1`, keep
  its rows paired with their requests and clear rows before reassignment.
  Use up to four queries per request, with enough Hot slots for their union.
  Capacity must be a power of two up to 8192 and divisible by `K`, a multiple
  of 64 up to 2048. The source must fit the 24-bit token range. The tables,
  state and scratch must fit on chip.
- Supply true cumulative query ends to both calls. Three requests with four
  queries each in a four-request graph use `[4, 8, 12, 12]`. Refill logical
  indices before each replay. Match removes future and invalid tokens, keeps
  valid entries in order and pads unused positions with `-1`. Write new KV
  before reusing rejected speculative positions.

### Copy and functional variants

Copy updates `selection_k_rope` and `selection_kv_cache` in place and returns `None`.
Caches use `[blocks, kv_block_size, channels]` and a common FP16, BF16 or INT8 dtype.
Full and selection caches must agree on block size and on each corresponding channel
width. RoPE supports up to 64 channels and KV up to 1024.

- `npu_avsg_match_functional` returns the three Match results followed by updated
  copies of the table, status and indices in that order.
- `npu_avsg_copy_functional` returns updated RoPE and KV cache copies in that order.

Both functional variants leave the original tensors unchanged. All four operators
provide Meta kernels. The two mutable operators support PyTorch Functionalize.

## Validation

Run the [single-card tests](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py)
from the repository root on a supported NPU.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py
```
