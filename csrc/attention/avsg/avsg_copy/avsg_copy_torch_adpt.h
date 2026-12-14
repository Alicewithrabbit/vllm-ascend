/** Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved. */
#pragma once

#include "avsg_copy_meta.h"
#include "../../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::avsg {

inline void copy(const at::Tensor& rope, const at::Tensor& cache, const at::Tensor& full_rope,
    const at::Tensor& full_cache, const at::Tensor& q_seq, const at::Tensor& mapping, const at::Tensor& count)
{
    EXEC_NPU_CMD(aclnnAvsgCopy, rope, cache, full_rope, full_cache, q_seq, mapping, count);
}

inline FunctionalCopyOutputs copy_functional(const at::Tensor& rope, const at::Tensor& cache,
    const at::Tensor& full_rope, const at::Tensor& full_cache, const at::Tensor& q_seq,
    const at::Tensor& mapping, const at::Tensor& count)
{
    auto next_rope = rope.clone();
    auto next_cache = cache.clone();
    avsg::copy(next_rope, next_cache, full_rope, full_cache, q_seq, mapping, count);
    return {std::move(next_rope), std::move(next_cache)};
}

} // namespace vllm_ascend::avsg
