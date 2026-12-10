# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""


def avsg_enabled(vllm_config) -> bool:
    """Return whether AVSG direct Host decode is enabled under HiSparse."""
    if getattr(getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None), "enable_avsg", False):
        return True
    extra = getattr(getattr(vllm_config, "kv_transfer_config", None), "kv_connector_extra_config", None) or {}
    return bool(extra.get("enable_avsg") or any(
        c.get("kv_connector") == "HiSparseConnector" and (c.get("kv_connector_extra_config") or {}).get("enable_avsg")
        for c in extra.get("connectors", ())
    ))
