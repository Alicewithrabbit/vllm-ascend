# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector

from vllm_ascend.hisparse import avsg_enabled
from vllm_ascend.hisparse.avsg import AVSGConnectorWorker, configure_avsg_scheduler
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        worker_cls = AVSGConnectorWorker if avsg_enabled(vllm_config) else AscendHiSparseConnectorWorker
        self.connector_worker = worker_cls(vllm_config, kv_cache_config)

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if avsg_enabled(self._vllm_config):
            configure_avsg_scheduler(self.connector_scheduler.coordinator)
