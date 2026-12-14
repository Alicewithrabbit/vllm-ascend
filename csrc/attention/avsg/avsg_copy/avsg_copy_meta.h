/** Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved. */
#pragma once

#include <ATen/ATen.h>

namespace vllm_ascend::avsg {

using FunctionalCopyOutputs = std::tuple<at::Tensor, at::Tensor>;

inline void copy_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&) {}

inline FunctionalCopyOutputs copy_functional_meta(const at::Tensor& rope, const at::Tensor& cache,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)
{
    return {at::empty_like(rope), at::empty_like(cache)};
}

} // namespace vllm_ascend::avsg
