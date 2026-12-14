/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "avsg_match_meta.h"
#include "../../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::avsg {

inline MatchOutputs match(const at::Tensor& table, const at::Tensor& status, const at::Tensor& indices,
    const at::Tensor& full_table, const at::Tensor& kv_seq, const at::Tensor& q_seq,
    int64_t selection_topk_block_size, int64_t kv_block_size)
{
    auto outputs = allocate_match_outputs(indices, kv_seq);
    EXEC_NPU_CMD(aclnnAvsgMatch, table, status, indices, full_table, kv_seq, q_seq,
        selection_topk_block_size, kv_block_size, std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs));
    return outputs;
}

inline MatchOutputs match_resident(const at::Tensor& hot_table, const at::Tensor& status, const at::Tensor& selected,
    const at::Tensor& source_table, const at::Tensor& kv_lengths, const at::Tensor& query_ends,
    const at::Tensor& logical_indices, const at::Tensor& resident_table, const at::Tensor& request_state,
    const at::Tensor& valid_rows, int64_t attention_block_stride, int64_t kv_block_size)
{
    auto outputs = allocate_match_outputs(selected, kv_lengths);
    constexpr int64_t selection_block_size = 1;
    EXEC_NPU_CMD(aclnnAvsgMatchV2, hot_table, status, selected, source_table, kv_lengths, query_ends,
        logical_indices, resident_table, request_state, valid_rows, selection_block_size, kv_block_size,
        attention_block_stride, std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs));
    return outputs;
}

inline FunctionalMatchOutputs match_functional(const at::Tensor& table, const at::Tensor& status,
    const at::Tensor& indices, const at::Tensor& full_table, const at::Tensor& kv_seq,
    const at::Tensor& q_seq, int64_t selection_topk_block_size, int64_t kv_block_size)
{
    auto next_table = table.clone();
    auto next_status = status.clone();
    auto next_indices = indices.clone();
    auto outputs = match(next_table, next_status, next_indices, full_table, kv_seq, q_seq,
        selection_topk_block_size, kv_block_size);
    return std::tuple_cat(std::move(outputs),
        std::make_tuple(std::move(next_table), std::move(next_status), std::move(next_indices)));
}

} // namespace vllm_ascend::avsg
