"""Grafana comparison behavior at the Prometheus query boundary."""

import pandas as pd
import pytest

from psap_mcp_server.src.tools import (
    energy_efficiency_tool,
    grafana_metrics_tool,
    performance_data_loader,
)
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
            "prompt toks": prompt,
            "output toks": output,
            "guidellm_start_time_ms": start,
            "guidellm_end_time_ms": start + 125_000,
        }
        for uuid, version in (("baseline", "older"), ("current", "newer"))
        for prompt, output, start in ((1000, 1000, 900_000), (8000, 800, 1_000_000))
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
            assert (params["start"], params["end"]) == (1000, 1125)
            query = params["query"]
            queries.append(query)
            result = [{"values": [[1000, "0.75"], [1060, "NaN"], [1120, "0.95"]]}]
            if "num_requests_waiting" in query and '"baseline"' in query:
                result = []
            return grafana_metrics_tool.httpx.Response(
                200, json={"status": "success", "data": {"result": result}}
            )

    monkeypatch.setattr(grafana_metrics_tool.httpx, "AsyncClient", GrafanaClient)

    ambiguous = await grafana_metrics_tool.query_grafana_metrics("baseline")
    assert ambiguous["status"] == "error"
    assert "1k/1k, 8k/800" in ambiguous["message"]
    assert queries == []

    result = await compare_grafana_metrics(
        run1_uuid="baseline",
        run2_uuid="current",
        run1_profile="8k/800",
        run2_profile="8000/800",
        metric_type="vllm",
        metrics=["vllm_kv_cache_usage", "vllm_requests_waiting", "gpu_utilization"],
    )

    assert result["status"] == "success"
    assert len(queries) == 4
    assert all(q.startswith(("vllm:kv_cache_usage_perc", "vllm:num_requests_waiting")) for q in queries)
    assert result["run1_info"]["version"] == "older"
    assert result["run1_info"]["errors"] == ["vllm_requests_waiting: No data found"]
    assert result["run1_info"]["profile"] == result["run2_info"]["profile"] == "8k/800"
    assert not result["run2_info"]["data_completeness"]["complete"]
    cache = result["comparison"]["vllm_kv_cache_usage"]
    assert cache["unit"] == "fraction (1.0 = 100%)"
    assert cache["run1"]["avg"] == 0.85
    assert cache["run1"]["data_points"] == 2
    assert cache["coverage"]["run1"]["missing_points"] == 1


def test_replica_deduplication_prefers_complete_series_and_fills_gaps():
    def series(replica, engine, points):
        return {
            "metric": {"prometheus_replica": replica, "engine": engine},
            "values": points,
        }

    primary = series("a", "0", [[1000, "1"], [1060, "NaN"], [1120, "2"]])
    secondary = series("b", "0", [[1000, "9"], [1060, "3"]])
    another_engine = series("b", "1", [[1000, "7"], [1060, "8"], [1120, "9"]])
    for replicas in ([primary, secondary], [secondary, primary]):
        result = grafana_metrics_tool._deduplicate_prometheus_replicas([*replicas, another_engine])
        assert result == [
            {"metric": {"engine": "0"}, "values": [(1000, 1.0), (1060, 3.0), (1120, 2.0)]},
            {"metric": {"engine": "1"}, "values": [(1000, 7.0), (1060, 8.0), (1120, 9.0)]},
        ]


@pytest.mark.asyncio
async def test_diagnostic_queries_stay_inside_workload_and_handle_counter_reset(monkeypatch):
    monkeypatch.setattr(performance_data_loader, "load_rhaiis_data", lambda: None)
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
            queries.append(params)
            if "num_preemptions_total" in params["query"]:
                values = [[1000, "10"], [1060, "12"], [1120, "1"], [1180, "4"]]
            else:
                values = [[1300, "0.007123"]]
            series = [
                {"metric": {"prometheus_replica": replica}, "values": values}
                for replica in ("a", "b")
            ]
            return grafana_metrics_tool.httpx.Response(
                200, json={"status": "success", "data": {"result": series}}
            )

    monkeypatch.setattr(grafana_metrics_tool.httpx, "AsyncClient", GrafanaClient)
    metrics = [
        "vllm_tpot_avg", "vllm_queue_time_avg", "vllm_prefill_time_avg",
        "vllm_decode_time_avg", "vllm_preemptions",
    ]
    result = await grafana_metrics_tool.query_grafana_metrics(
        "benchmark", start_time="1000", end_time="1300", metrics=metrics,
    )

    assert result["status"] == "success"
    assert [q["start"] for q in queries] == [1300, 1300, 1300, 1300, 1000]
    assert "vllm:request_time_per_output_token_seconds_sum" in queries[0]["query"]
    assert result["metrics"]["vllm_tpot_avg"]["summary"]["avg"] == 0.007123
    assert result["metrics"]["vllm_preemptions"]["summary"]["total_increase"] == 6


@pytest.mark.asyncio
async def test_energy_uses_workload_specific_grafana_power_for_same_uuid(monkeypatch):
    runs = pd.DataFrame([
        {
            "uuid": "shared-run", "version": "RHAIIS-3.6-GA", "model": "example/model",
            "accelerator": "H200", "TP": 1, "prompt toks": prompt, "output toks": output,
            "output_tok/sec": 100.0, "intended concurrency": 1,
        }
        for prompt, output in ((1000, 1000), (8000, 800))
    ])
    monkeypatch.setattr(energy_efficiency_tool, "load_rhaiis_data", lambda: runs)
    compared_power = {"1000/1000": 250, "8000/800": 400}
    queries = []

    async def query(*, deployment_uuid, profile, metrics):
        queries.append((deployment_uuid, profile))
        return {"status": "success", "metrics": {"gpu_power_usage": {"summary": {"avg": compared_power[profile]}}}}

    monkeypatch.setattr(energy_efficiency_tool, "query_grafana_metrics", query)
    result = await energy_efficiency_tool.calculate_energy_efficiency()

    assert sorted(queries) == [("shared-run", "1000/1000"), ("shared-run", "8000/800")]
    assert {item["profile"]: item["avg_gpu_power_kw"] for item in result["energy_analysis"]} == {
        "1000/1000": 0.25, "8000/800": 0.4,
    }
    assert result["statistics"]["grafana_measured_count"] == 2
