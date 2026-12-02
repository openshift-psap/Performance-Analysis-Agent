"""Grafana comparison behavior at the Prometheus query boundary."""

import pandas as pd
import pytest

from psap_mcp_server.src.tools import (
    energy_efficiency_tool,
    grafana_metrics_tool,
    performance_data_loader,
    query_performance_tool,
)
from psap_mcp_server.src.tools.compare_grafana_metrics_tool import (
    compare_grafana_metrics,
)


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
        "vllm_decode_time_avg", "vllm_preemptions", "vllm_inter_token_latency_avg",
    ]
    result = await grafana_metrics_tool.query_grafana_metrics(
        "benchmark", start_time="1000", end_time="1300", metrics=metrics,
    )

    assert result["status"] == "success"
    assert [q["start"] for q in queries] == [1300, 1300, 1300, 1300, 1000, 1300]
    assert "vllm:request_time_per_output_token_seconds_sum" in queries[0]["query"]
    assert "vllm:time_per_output_token_seconds_sum" not in queries[0]["query"]
    assert "vllm:inter_token_latency_seconds_sum" in queries[-1]["query"]
    assert "vllm:time_per_output_token_seconds_sum" in queries[-1]["query"]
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
        return {
            "status": "success",
            "metrics": {"gpu_power_usage": {
                "summary": {"avg": compared_power[profile]},
                "coverage": {"missing_points": 0},
            }},
        }

    monkeypatch.setattr(energy_efficiency_tool, "query_grafana_metrics", query)
    result = await energy_efficiency_tool.calculate_energy_efficiency()

    assert sorted(queries) == [("shared-run", "1000/1000"), ("shared-run", "8000/800")]
    assert {item["profile"]: item["avg_gpu_power_kw"] for item in result["energy_analysis"]} == {
        "1000/1000": 0.25, "8000/800": 0.4,
    }
    assert result["statistics"]["grafana_measured_count"] == 2


def _series(labels, values):
    return {"metric": labels, "values": [[time, str(value)] for time, value in values]}


def _mock_prometheus(monkeypatch, response_for):
    class GrafanaClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url, *, params, headers):
            return grafana_metrics_tool.httpx.Response(
                200, json={"status": "success", "data": {"result": response_for(params["query"])}},
            )

    monkeypatch.setattr(grafana_metrics_tool.settings, "GRAFANA_API_TOKEN", "test-only")
    monkeypatch.setattr(grafana_metrics_tool.httpx, "AsyncClient", GrafanaClient)


@pytest.mark.asyncio
@pytest.mark.parametrize("gap_value", [9, 11])
async def test_preemption_counter_does_not_fill_gaps_from_another_replica(monkeypatch, gap_value):
    monkeypatch.setattr(performance_data_loader, "load_rhaiis_data", lambda: None)
    replicas = [
        _series({"prometheus_replica": "a"}, [(1000, 10), (1120, 12), (1180, 13)]),
        _series({"prometheus_replica": "b"}, [(1060, gap_value)]),
    ]
    _mock_prometheus(monkeypatch, lambda _: replicas)

    result = await grafana_metrics_tool.query_grafana_metrics(
        "benchmark", start_time="1000", end_time="1180", metrics=["vllm_preemptions"],
    )

    metric = result["metrics"]["vllm_preemptions"]
    assert metric["summary"]["total_increase"] == 3
    assert metric["coverage"]["missing_points"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize(("accelerator", "memory_metric", "memory_unit"), [
    ("H200", "DCGM_FI_DEV_FB_USED", "MiB"),
    ("MI300X", "gpu_used_vram", "MB"),
])
async def test_coverage_counts_missing_gpus_and_nonfinite_series(
    monkeypatch, complete, accelerator, memory_metric, memory_unit,
):
    runs = pd.DataFrame([{
        "uuid": "benchmark", "accelerator": accelerator, "TP": 2,
        "guidellm_start_time_ms": 1_000_000, "guidellm_end_time_ms": 1_120_000,
    }])
    monkeypatch.setattr(performance_data_loader, "load_rhaiis_data", lambda: runs)

    def grid(value):
        return [(1000, value), (1060, value), (1120, value)]

    def response_for(query):
        if "request_success_total" in query:
            return [_series({"cluster": "test"}, grid(2))]
        if "kv_cache_usage" in query:
            return [
                _series({"engine": "0"}, grid(0.5)),
                _series({"engine": "1"}, grid(0.6 if complete else "NaN")),
            ]
        if memory_metric in query:
            return [_series({"gpu": str(i)}, grid(200)) for i in range(2 if complete else 1)]
        if "POWER_USAGE" in query or "gpu_package_power" in query:
            return [_series({"gpu": str(i)}, grid(250)) for i in range(2 if complete else 1)]
        return [_series({"gpu": str(i)}, grid(80)) for i in range(2)]

    _mock_prometheus(monkeypatch, response_for)
    result = await grafana_metrics_tool.query_grafana_metrics(
        "benchmark", metrics=["gpu_memory_used", "vllm_kv_cache_usage"],
    )
    memory = result["metrics"]["gpu_memory_used"]
    cache = result["metrics"]["vllm_kv_cache_usage"]

    assert result["data_completeness"]["complete"] is complete
    assert memory["unit"] == memory_unit
    assert memory["coverage"]["missing_gpus"] == ([] if complete else [1])
    assert memory["coverage"]["missing_points"] == (0 if complete else 3)
    assert cache["coverage"]["series_count"] == 2
    assert cache["coverage"]["missing_points"] == (0 if complete else 3)
    assert cache["summary"]["data_points"] == (6 if complete else 3)
    assert await energy_efficiency_tool._get_gpu_power_from_grafana("benchmark") == (
        250 if complete else None
    )


@pytest.mark.asyncio
async def test_energy_aggregates_deployments_in_the_selected_run(monkeypatch):
    common = {
        "model": "example/model", "accelerator": "H200", "version": "RHAIIS-3.6-GA",
        "TP": 2, "prompt toks": 1000, "output toks": 1000,
    }
    runs = pd.DataFrame([
        {
            **common, "mlflow_run_id": cohort, "uuid": uuid,
            "intended concurrency": concurrency, "output_tok/sec": throughput,
            "guidellm_start_time_ms": start,
        }
        for cohort, uuid, concurrency, throughput, start in [
            ("older", "old", 1, 150, 1_000_000),
            ("latest", "first", 1, 100, 2_000_000),
            ("latest", "second", 8, 300, 3_000_000),
        ]
    ])
    monkeypatch.setattr(energy_efficiency_tool, "load_rhaiis_data", lambda: runs)
    calls = []

    async def fetch_power(uuid, profile):
        calls.append((uuid, profile))
        return 200 if uuid == "first" else None

    monkeypatch.setattr(energy_efficiency_tool, "_get_gpu_power_from_grafana", fetch_power)
    result = await energy_efficiency_tool.calculate_energy_efficiency()

    assert sorted(calls) == [("first", "1000/1000"), ("second", "1000/1000")]
    assert result["statistics"]["total_configurations"] == 1
    assert result["statistics"]["mixed_power_count"] == 1
    analysis, = result["energy_analysis"]
    assert analysis["num_concurrencies"] == 2
    assert analysis["total_tokens_generated"] == 180_000
    assert analysis["total_energy_kwh"] == pytest.approx(0.1688)
    assert analysis["power_data_source"] == "mixed"


@pytest.mark.asyncio
async def test_comparison_retains_diagnostics_when_metrics_do_not_overlap(monkeypatch):
    async def query(*, deployment_uuid, **kwargs):
        metric = "cache" if deployment_uuid == "baseline" else "waiting"
        return {"status": "success", "metrics": {metric: {}}, "errors": [f"{metric} only"]}

    monkeypatch.setattr(
        "psap_mcp_server.src.tools.compare_grafana_metrics_tool.query_grafana_metrics", query,
    )
    result = await compare_grafana_metrics(run1_uuid="baseline", run2_uuid="current")

    assert result["status"] == "error"
    assert result["run1_info"]["metrics_available"] == ["cache"]
    assert result["run2_info"]["errors"] == ["waiting only"]


@pytest.mark.asyncio
async def test_gpu_comparison_keeps_values_separate_when_units_differ(monkeypatch):
    async def query(*, deployment_uuid, **kwargs):
        unit = "MiB" if deployment_uuid == "nvidia" else "MB"
        return {"status": "success", "metrics": {
            "gpu_memory_used": {"unit": unit, "summary": {"avg": 1024}},
        }}

    monkeypatch.setattr(
        "psap_mcp_server.src.tools.compare_grafana_metrics_tool.query_grafana_metrics", query,
    )
    result = await compare_grafana_metrics(run1_uuid="nvidia", run2_uuid="amd")

    memory = result["comparison"]["gpu_memory_used"]
    assert memory["units"] == {"run1": "MiB", "run2": "MB"}
    assert memory["differences"] == {}


@pytest.mark.asyncio
async def test_performance_results_provide_the_exact_grafana_window(monkeypatch):
    common = {
        "uuid": "shared", "model": "test/model", "accelerator": "H200",
        "version": "RHAIIS-3.6-GA", "TP": 1, "output_tok/sec": 100,
        "prompt toks": 1000, "output toks": 1000,
    }
    rows = pd.DataFrame([
        {**common, "guidellm_start_time_ms": "1000000", "guidellm_end_time_ms": "1300000"},
        {**common, "guidellm_start_time_ms": "2000000", "guidellm_end_time_ms": "2600000"},
    ])
    monkeypatch.setattr(query_performance_tool, "load_rhaiis_data", lambda: rows)
    monkeypatch.setattr(performance_data_loader, "load_rhaiis_data", lambda: rows)
    result = await query_performance_tool.query_performance_metrics()

    assert [row["grafana_time_range"] for row in result["data"]] == [
        {"start_time": "1000", "end_time": "1300"},
        {"start_time": "2000", "end_time": "2600"},
    ]

    _mock_prometheus(monkeypatch, lambda _: [_series({}, [(2000, 0.8)])])
    ambiguous = await grafana_metrics_tool.query_grafana_metrics(
        "shared", profile="1k/1k", metrics=["vllm_kv_cache_usage"],
    )
    assert "Multiple benchmark windows" in ambiguous["message"]

    exact = await grafana_metrics_tool.query_grafana_metrics(
        "shared", profile="1k/1k", metrics=["vllm_kv_cache_usage"],
        **result["data"][1]["grafana_time_range"],
    )
    assert exact["status"] == "success"
    assert exact["time_range_expected"]["start"] == "2000"
    assert exact["time_range_expected"]["end"] == "2600"
