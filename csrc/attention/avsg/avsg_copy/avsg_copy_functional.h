/** Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved. */
#pragma once

#include "../avsg_functional.h"
#include "avsg_copy_torch_adpt.h"

namespace vllm_ascend::avsg {

inline void functionalize_copy(c10::DispatchKeySet, const at::Tensor& rope, const at::Tensor& cache,
    const at::Tensor& full_rope, const at::Tensor& full_cache, const at::Tensor& q_seq,
    const at::Tensor& mapping, const at::Tensor& count)
{
    using namespace at::functionalization::impl;
    TORCH_CHECK(isFunctionalTensor(rope) && isFunctionalTensor(cache),
        "npu_avsg_copy requires functionalized RoPE and KV caches when functionalizing mutations");
    static const auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("_C_ascend::npu_avsg_copy_functional", "")
        .typed<decltype(copy_functional)>();
    FunctionalCopyOutputs outputs;
    {
        at::AutoDispatchSkipFunctionalize guard;
        outputs = op.call(unwrap(rope), unwrap(cache), unwrap(full_rope), unwrap(full_cache),
            unwrap(q_seq), unwrap(mapping), unwrap(count));
    }
    commit(rope, std::get<0>(outputs));
    commit(cache, std::get<1>(outputs));
}

} // namespace vllm_ascend::avsg
