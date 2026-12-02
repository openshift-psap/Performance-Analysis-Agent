"""Grafana comparison behavior at the Prometheus query boundary."""

import pandas as pd
import pytest

from psap_mcp_server.src.tools import grafana_metrics_tool, performance_data_loader
from psap_mcp_server.src.tools.compare_grafana_metrics_tool import compare_grafana_metrics


@pytest.mark.asyncio
async def test_vllm_comparison_queries_only_requested_telemetry(monkeypatch):
    runs = pd.DataFrame([
        {
            "uuid": uuid,
            "version": version,
            "accelerator": "H200",
            "model": "example/model",
            "TP": 8,
            "guidellm_start_time_ms": 1_000_000,
            "guidellm_end_time_ms": 1_125_000,
        }
        for uuid, version in (("baseline", "older"), ("current", "newer"))
    ])
    monkeypatch.setattr(performance_data_loader, "load_rhaiis_data", lambda: runs)
    monkeypatch.setattr(grafana_metrics_tool.settings, "GRAFANA_API_TOKEN", "test-only")
    queries = []

    class GrafanaClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url, *, params, headers):
            query = params["query"]
            queries.append(query)
            result = [{"values": [[1000, "0.75"], [1060, "NaN"], [1120, "0.95"]]}]
            if "num_requests_waiting" in query and '"baseline"' in query:
                result = []
            return grafana_metrics_tool.httpx.Response(
                200, json={"status": "success", "data": {"result": result}}
            )

    monkeypatch.setattr(grafana_metrics_tool.httpx, "AsyncClient", GrafanaClient)

    result = await compare_grafana_metrics(
        run1_uuid="baseline",
        run2_uuid="current",
        metric_type="vllm",
        metrics=["vllm_kv_cache_usage", "vllm_requests_waiting", "gpu_utilization"],
    )

    assert result["status"] == "success"
    assert len(queries) == 4
    assert all(q.startswith(("vllm:kv_cache_usage_perc", "vllm:num_requests_waiting")) for q in queries)
    assert result["run1_info"]["version"] == "older"
    assert result["run1_info"]["errors"] == ["vllm_requests_waiting: No data found"]
    assert result["run2_info"]["data_completeness"]["complete"]
    cache = result["comparison"]["vllm_kv_cache_usage"]
    assert cache["unit"] == "fraction (1.0 = 100%)"
    assert cache["run1"]["avg"] == 0.85
    assert cache["run1"]["data_points"] == 2
