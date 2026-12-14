// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>

namespace vllm_ascend::avsg {

inline at::Tensor unwrap(const at::Tensor& tensor)
{
    // Read-only inputs may be captured constants outside the functionalized function.
    if (!at::functionalization::impl::isFunctionalTensor(tensor)) {
        return tensor;
    }
    at::functionalization::impl::sync(tensor);
    return at::functionalization::impl::from_functional_tensor(tensor);
}

inline void commit(const at::Tensor& tensor, const at::Tensor& updated)
{
    at::functionalization::impl::replace_(tensor, updated);
    at::functionalization::impl::commit_update(tensor);
    at::functionalization::impl::sync(tensor);
}

} // namespace vllm_ascend::avsg
