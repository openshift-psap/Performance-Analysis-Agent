"""MCP tool for querying Grafana metrics via Prometheus API.

This tool fetches GPU and vLLM performance metrics from Grafana dashboards for specific benchmark runs.
Supports both NVIDIA GPUs (DCGM metrics) and AMD MI300X GPUs (ROCm metrics).
"""

from datetime import datetime
from math import isfinite
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from psap_mcp_server.src.settings import settings

from .profile_utils import format_profile_shorthand, parse_profile


# GPU metric mappings for different accelerator types
# NVIDIA uses DCGM (Data Center GPU Manager) metrics
NVIDIA_GPU_METRICS = {
    "gpu_utilization": "DCGM_FI_DEV_GPU_UTIL",
    "gpu_memory_used": "DCGM_FI_DEV_FB_USED",
    "gpu_memory_free": "DCGM_FI_DEV_FB_FREE",
    "gpu_temperature": "DCGM_FI_DEV_GPU_TEMP",
    "gpu_power_usage": "DCGM_FI_DEV_POWER_USAGE",
    "gpu_sm_clock": "DCGM_FI_DEV_SM_CLOCK",
    "gpu_mem_clock": "DCGM_FI_DEV_MEM_CLOCK",
}

# AMD MI300X uses ROCm SMI metrics
AMD_GPU_METRICS = {
    "gpu_utilization": "gpu_gfx_activity",
    "gpu_memory_used": "gpu_used_vram",
    "gpu_memory_free": "gpu_free_vram",
    "gpu_temperature": "gpu_junction_temperature",
    "gpu_power_usage": "gpu_package_power",
    "gpu_sm_clock": 'gpu_clock{clock_type="GPU_CLOCK_TYPE_SYSTEM"}',
    "gpu_mem_clock": 'gpu_clock{clock_type="GPU_CLOCK_TYPE_MEMORY"}',
    # AMD-specific additional metrics
    "gpu_memory_temperature": "gpu_memory_temperature",
    "gpu_energy_consumed": "gpu_energy_consumed",
    "gpu_memory_controller_activity": "gpu_umc_activity",
}

# Accelerator type detection from CSV accelerator column
NVIDIA_ACCELERATORS = {"H200"}
AMD_ACCELERATORS = {"MI300X"}

_VLLM_METRIC_UNITS = {
    "vllm_request_rate": "requests/second",
    "vllm_request_total": "requests (cumulative counter)",
    "vllm_kv_cache_usage": "fraction (1.0 = 100%)",
    "vllm_requests_running": "requests",
    "vllm_requests_waiting": "requests",
    "vllm_ttft_avg": "seconds",
    "vllm_tpot_avg": "seconds",
    "vllm_e2e_latency_avg": "seconds",
}
_DEFAULT_VLLM_METRICS = tuple(_VLLM_METRIC_UNITS)
_VLLM_METRIC_UNITS.update({
    "vllm_inter_token_latency_avg": "seconds",
    "vllm_queue_time_avg": "seconds",
    "vllm_prefill_time_avg": "seconds",
    "vllm_decode_time_avg": "seconds",
    "vllm_preemptions": "preemptions",
})
_VLLM_LATENCY_HISTOGRAMS = {
    "vllm_ttft_avg": "time_to_first_token_seconds",
    "vllm_tpot_avg": "request_time_per_output_token_seconds",
    "vllm_inter_token_latency_avg": "inter_token_latency_seconds",
    "vllm_e2e_latency_avg": "e2e_request_latency_seconds",
    "vllm_queue_time_avg": "request_queue_time_seconds",
    "vllm_prefill_time_avg": "request_prefill_time_seconds",
    "vllm_decode_time_avg": "request_decode_time_seconds",
}
_DEFAULT_GPU_METRICS = (
    "gpu_utilization", "gpu_memory_used", "gpu_memory_free",
    "gpu_temperature", "gpu_power_usage",
)
_SAMPLING_STEP_SECONDS = 60
_GPU_METRIC_UNITS = {
    "gpu_utilization": "%",
    "gpu_temperature": "°C",
    "gpu_power_usage": "W",
    "gpu_sm_clock": "MHz",
    "gpu_mem_clock": "MHz",
    "gpu_memory_temperature": "°C",
    "gpu_energy_consumed": "µJ (cumulative counter)",
    "gpu_memory_controller_activity": "%",
}
_GPU_MEMORY_UNITS = {"nvidia": "MiB", "amd": "MB"}


def _resolve_run_window(
    rows: pd.DataFrame, profile: Optional[str], start: Optional[str], end: Optional[str],
) -> tuple[pd.DataFrame, Optional[str], Optional[str], Optional[str]]:
    """Resolve one workload window while preserving explicit timestamp overrides."""
    selected_profile = None
    if profile is not None:
        try:
            prompt, output = parse_profile(profile)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Provide profile as input/output token counts, such as 8k/800.") from exc
        selected_profile = format_profile_shorthand(prompt, output)
        rows = rows[(rows["prompt toks"] == prompt) & (rows["output toks"] == output)]
        if rows.empty:
            raise ValueError(f"No benchmark rows found for profile {selected_profile} on this deployment.")

    if (start is not None and end is not None) or rows.empty:
        return rows, selected_profile, start, end

    profile_columns = ["prompt toks", "output toks"]
    if set(profile_columns).issubset(rows.columns):
        profiles = rows[profile_columns].dropna().drop_duplicates()
        if len(profiles) > 1:
            choices = ", ".join(
                format_profile_shorthand(int(prompt), int(output))
                for prompt, output in profiles.itertuples(index=False, name=None)
            )
            raise ValueError(f"Deployment has multiple workload profiles: {choices}. Specify a profile or both timestamps.")
        if len(profiles) == 1:
            prompt, output = profiles.iloc[0]
            selected_profile = format_profile_shorthand(int(prompt), int(output))

    time_columns = ["guidellm_start_time_ms", "guidellm_end_time_ms"]
    windows = rows.reindex(columns=time_columns).apply(pd.to_numeric, errors="coerce").dropna()
    windows = windows[windows[time_columns[0]] < windows[time_columns[1]]].drop_duplicates()
    if len(windows) > 1:
        raise ValueError("Multiple benchmark windows match this deployment and profile. Provide both timestamps.")
    if len(windows) == 1:
        start_ms, end_ms = windows.iloc[0]
        if start is None:
            start = str(int(start_ms / 1000))
        if end is None:
            end = str(int(end_ms / 1000))
    return rows, selected_profile, start, end


def _deduplicate_prometheus_replicas(
    series: list[dict], *, fill_gaps: bool = True,
) -> list[dict]:
    """Keep one logical series, optionally filling gaps from other replicas."""
    groups = {}
    for item in series:
        labels = item.get("metric", {})
        replica = labels.get("prometheus_replica", "")
        key = tuple(sorted((name, value) for name, value in labels.items() if name != "prometheus_replica"))
        samples = {}
        for timestamp, value in item.get("values", []):
            number = float(value)
            if isfinite(number):
                samples[timestamp] = number
        groups.setdefault(key, []).append((replica, samples))

    result = []
    for labels, replicas in groups.items():
        # Choose the most complete replica. Break ties by replica label so
        # overlapping data is independent of Grafana response order.
        replicas.sort(key=lambda entry: (-len(entry[1]), entry[0]))
        if not fill_gaps:
            replicas = replicas[:1]
        merged = {}
        for _, samples in replicas:
            for timestamp, value in samples.items():
                merged.setdefault(timestamp, value)
        result.append({"metric": dict(labels), "values": sorted(merged.items())})
    return result


def _sample_coverage(
    series: list[dict], start: int, end: int, *, missing_series: int = 0,
) -> dict:
    """Check the sampling grid separately for each logical series."""
    expected = range(start, end + 1, _SAMPLING_STEP_SECONDS)
    observed = [{timestamp for timestamp, _ in item["values"]} for item in series]
    missing = sum(len(expected) - sum(t in times for t in expected) for times in observed)
    return {
        "series_count": len(observed) + missing_series,
        "expected_points_per_series": len(expected),
        "missing_points": missing + missing_series * len(expected),
    }


def _gpu_identity(labels: dict) -> str | int | None:
    """Use hardware identity or a node-scoped index across metric responses."""
    uuid = labels.get("UUID") or labels.get("gpu_uuid")
    if uuid:
        return uuid
    index = labels.get("gpu") or labels.get("GPU") or labels.get("gpu_id") or labels.get("gpu_index")
    if index is None:
        return None
    host = labels.get("Hostname") or labels.get("hostname") or labels.get("node") or labels.get("instance")
    if host:
        return f"{host}/{index}"
    return int(index) if str(index).isdigit() else index


def _histogram_average(histogram: str, selector: str, lookback: int) -> str:
    window = f"{{{selector}}}[{lookback}s]"
    return f"rate(vllm:{histogram}_sum{window}) / rate(vllm:{histogram}_count{window})"


def _counter_increase(series: list[dict]) -> Optional[float]:
    """Sum observed increases across logical series after replica deduplication."""
    if any(len(item["values"]) < 2 for item in series):
        return None
    return sum(
        after - before if after >= before else after
        for item in series
        for (_, before), (_, after) in zip(item["values"], item["values"][1:])
    )


def get_accelerator_type(accelerator: str) -> str:
    """Determine if accelerator is NVIDIA or AMD based on name."""
    accelerator_upper = accelerator.upper() if accelerator else ""
    
    for nvidia_acc in NVIDIA_ACCELERATORS:
        if nvidia_acc in accelerator_upper:
            return "nvidia"
    
    for amd_acc in AMD_ACCELERATORS:
        if amd_acc in accelerator_upper:
            return "amd"
    
    # Default to NVIDIA for unknown accelerators
    return "nvidia"


async def query_grafana_metrics(
    deployment_uuid: str,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    metrics: Optional[List[str]] = None,
    metric_type: Optional[str] = None,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Query vLLM and GPU metrics from Grafana for a specific benchmark run.
    
    Automatically detects GPU type (NVIDIA/AMD) from the CSV and queries appropriate metrics.
    
    TOOL_NAME=query_grafana_metrics
    DISPLAY_NAME=Query Grafana vLLM and GPU Metrics for Benchmark Run
    USECASE=Fetch recorded vLLM inference and GPU hardware metrics from Grafana for specific benchmark runs. Supports NVIDIA (DCGM) and AMD MI300X (ROCm) GPUs.
    INSTRUCTIONS=Use the benchmark deployment UUID and workload profile. If the UUID contains multiple workloads, supply the profile or both timestamps. For KV-cache pressure and queueing query vllm_kv_cache_usage, vllm_requests_running, and vllm_requests_waiting together. Check summaries, units, errors and time ranges.
    INPUT_DESCRIPTION=deployment_uuid (str, required): Deployment UUID from consolidated_dashboard.csv; profile (str, optional): Input/output tokens such as 8k/800; start_time/end_time (str, optional): Unix timestamps in seconds (defaults to the selected profile window); metrics (list[str], optional): Exact tool metric keys; metric_type (str, optional): vllm, dcgm (GPU telemetry), or both
    OUTPUT_DESCRIPTION=Dictionary with vLLM metrics (request rates, latency) and GPU metrics (utilization, memory, temperature, power) - automatically uses correct metric names for NVIDIA or AMD GPUs
    EXAMPLES=query_grafana_metrics(deployment_uuid="94794a83-14a6-4dc0-8dc2-81645a7b05e6", metrics=["vllm_kv_cache_usage", "vllm_requests_running", "vllm_requests_waiting"])
    PREREQUISITES=Grafana API token set in GRAFANA_API_TOKEN environment variable, deployment UUID from performance data, data within retention period (typically 7 days)
    RELATED_TOOLS=query_performance_metrics, compare_configurations
    
    Args:
        deployment_uuid: Deployment UUID from the benchmark run (from CSV 'uuid' column)
        profile: Input/output token profile used to select the workload window.
        start_time: Unix timestamp (seconds since epoch) - optional, will use CSV times if not provided
        end_time: Unix timestamp (seconds since epoch) - optional, will use CSV times if not provided
        metrics: List of specific metrics to query. Available metrics:
            **vLLM Metrics:**
            - "vllm_request_rate": Request rate (requests/sec)
            - "vllm_request_total": Total successful requests (counter)
            - "vllm_kv_cache_usage": Fraction of used KV-cache blocks (1.0 = 100%)
            - "vllm_requests_running": Number of requests currently running
            - "vllm_requests_waiting": Number of requests waiting
            - "vllm_ttft_avg": Average Time to First Token (seconds)
            - "vllm_tpot_avg": Average per-request time per output token (seconds)
            - "vllm_inter_token_latency_avg": Average latency between output tokens (seconds)
            - "vllm_e2e_latency_avg": Average End-to-End Latency (seconds)
            - "vllm_queue_time_avg": Average time requests spend waiting (seconds)
            - "vllm_prefill_time_avg": Average request prefill time (seconds)
            - "vllm_decode_time_avg": Average request decode time (seconds)
            - "vllm_preemptions": Observed counter increase over the sampled time range
            
            **GPU Metrics (works for both NVIDIA and AMD):**
            - "gpu_utilization": GPU utilization percentage (0-100%)
            - "gpu_memory_used": GPU memory used (see returned vendor unit)
            - "gpu_memory_free": GPU memory free (see returned vendor unit)
            - "gpu_temperature": GPU temperature (Celsius)
            - "gpu_power_usage": Power consumption (watts)
            - "gpu_sm_clock": SM/GFX clock speed (MHz)
            - "gpu_mem_clock": Memory clock speed (MHz)
            
            **AMD MI300X Additional Metrics:**
            - "gpu_memory_temperature": GPU memory temperature (Celsius)
            - "gpu_energy_consumed": Total energy consumption (microjoules)
            - "gpu_memory_controller_activity": Memory controller activity (%)
            
            - "all": Default metrics for the selected category
        metric_type: "vllm", "dcgm" (GPU metrics for NVIDIA or AMD), or "both".
    
    Returns:
        Dictionary containing:
        - status: "success" or "error"
        - deployment_uuid: UUID of the benchmark run
        - accelerator: GPU type detected (e.g., "H200", "MI300X")
        - accelerator_vendor: "nvidia" or "amd"
        - cluster: Cluster name where the run executed
        - time_range: {"start": start_time, "end": end_time}
        - metrics: Dictionary of metric name -> data points (includes all GPUs)
        - metrics[metric]["summary"]: Aggregate statistics for a returned metric
        - message: Status message
    """
    metric_type = (metric_type or "both").strip().lower()
    metric_prefix = {"vllm": "vllm_", "dcgm": "gpu_", "both": ""}.get(metric_type)
    if metric_prefix is None:
        return {"status": "error", "message": "metric_type must be vllm, dcgm, or both."}
    # Validate Grafana configuration
    if not settings.GRAFANA_API_TOKEN:
        return {
            "status": "error",
            "message": "Grafana API token not configured. Please set GRAFANA_API_TOKEN environment variable.",
            "deployment_uuid": deployment_uuid,
        }
    
    # Load run metadata from CSV (time range, TP value, accelerator type, etc.)
    tp_value = None
    model_name = None
    version = None
    accelerator = None
    selected_profile = None
    accelerator_vendor = "nvidia"  # Default
    
    try:
        from psap_mcp_server.src.tools.performance_data_loader import load_rhaiis_data
        df = load_rhaiis_data()
        
        # Find the run with matching UUID
        run_data = df[df["uuid"] == deployment_uuid] if df is not None else pd.DataFrame()
        run_data, selected_profile, start_time, end_time = _resolve_run_window(
            run_data, profile, start_time, end_time,
        )
        if not run_data.empty:
            row = run_data.iloc[0]
            
            # Get accelerator type to determine which metrics to use
            accelerator = row.get("accelerator", "")
            accelerator_vendor = get_accelerator_type(accelerator)
            
            # Get TP value (number of GPUs used)
            tp_value = int(row.get("TP")) if pd.notna(row.get("TP")) else None
            model_name = row.get("model")
            version = row.get("version")
    except ValueError as e:
        return {"status": "error", "message": str(e), "deployment_uuid": deployment_uuid}
    except Exception as e:
        return {
            "status": "error",
            "message": f"Could not load run metadata from CSV: {e}",
            "deployment_uuid": deployment_uuid,
        }
    
    if not start_time or not end_time:
        return {
            "status": "error",
            "message": "Time range not found in CSV and not provided. Please specify start_time and end_time.",
            "deployment_uuid": deployment_uuid,
        }
    try:
        start_unix, end_unix = int(start_time), int(end_time)
        if start_unix >= end_unix:
            raise ValueError
    except (TypeError, ValueError):
        return {
            "status": "error",
            "message": "Provide increasing start_time and end_time as Unix timestamps in seconds.",
            "deployment_uuid": deployment_uuid,
        }
    
    # Select GPU metric mappings based on accelerator type
    gpu_metric_map = AMD_GPU_METRICS if accelerator_vendor == "amd" else NVIDIA_GPU_METRICS
    
    # Resolve the requested metric group before making any Grafana calls.
    if not metrics or "all" in metrics:
        metrics = [*_DEFAULT_VLLM_METRICS, *_DEFAULT_GPU_METRICS]
        if accelerator_vendor == "amd":
            metrics.extend([
                "gpu_memory_temperature",
                "gpu_energy_consumed",
                "gpu_memory_controller_activity",
            ])
    metrics = list(dict.fromkeys(metric for metric in metrics if metric.startswith(metric_prefix)))
    if not metrics:
        return {"status": "error", "message": f"No requested metrics match {metric_type}."}
    needs_gpu = any(metric in gpu_metric_map for metric in metrics)
    
    # First, query a vLLM metric to get the cluster label (needed for DCGM metrics)
    # DCGM metrics don't have deployment_uuid label, but they have cluster label
    cluster_name = None
    
    if needs_gpu:
        # Try to get cluster from vLLM metrics
        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            url = f"{settings.GRAFANA_URL}/api/datasources/uid/{settings.GRAFANA_DATASOURCE_UID}/resources/api/v1/query_range"
            headers = {
                "Authorization": f"Bearer {settings.GRAFANA_API_TOKEN}",
                "Content-Type": "application/json",
            }

            params = {
                "query": f'vllm:request_success_total{{deployment_uuid="{deployment_uuid}"}}',
                "start": start_unix,
                "end": end_unix,
                "step": "300",
            }

            try:
                response = await client.get(url, params=params, headers=headers)
                if response.status_code == 200:
                    data = response.json()
                    results_data = data.get("data", {}).get("result", [])
                    if results_data:
                        # Extract cluster from first result
                        cluster_name = results_data[0].get("metric", {}).get("cluster")
            except Exception:
                pass  # Will handle missing cluster later

    if not needs_gpu:
        cluster_note = "Only deployment-scoped metrics were requested."
    elif not cluster_name:
        # If no cluster found, can only query vLLM metrics
        cluster_note = "GPU metrics unavailable (cluster not found)"
    else:
        vendor_name = "ROCm/AMD" if accelerator_vendor == "amd" else "DCGM/NVIDIA"
        cluster_note = f"{vendor_name} GPU metrics queried from cluster: {cluster_name}"
    
    # Define Prometheus queries for each metric
    # vLLM metrics use deployment_uuid, DCGM metrics use cluster
    deployment_selector = f'deployment_uuid="{deployment_uuid}"'
    latency_lookback = min(300, end_unix - start_unix)
    latency_queries = {
        key: _histogram_average(histogram, deployment_selector, latency_lookback)
        for key, histogram in _VLLM_LATENCY_HISTOGRAMS.items()
    }
    # Older exporters use a different name for the same per-token observations.
    legacy_itl = _histogram_average("time_per_output_token_seconds", deployment_selector, latency_lookback)
    itl = latency_queries["vllm_inter_token_latency_avg"]
    latency_queries["vllm_inter_token_latency_avg"] = f"({itl}) or ({legacy_itl})"
    metric_queries = {
        # vLLM metrics
        "vllm_request_rate": f'rate(vllm:request_success_total{{deployment_uuid="{deployment_uuid}"}}[5m])',
        "vllm_request_total": f'vllm:request_success_total{{deployment_uuid="{deployment_uuid}"}}',
        "vllm_kv_cache_usage": f'vllm:kv_cache_usage_perc{{deployment_uuid="{deployment_uuid}"}}',
        "vllm_requests_running": f'vllm:num_requests_running{{deployment_uuid="{deployment_uuid}"}}',
        "vllm_requests_waiting": f'vllm:num_requests_waiting{{deployment_uuid="{deployment_uuid}"}}',
        "vllm_preemptions": f'vllm:num_preemptions_total{{{deployment_selector}}}',
        **latency_queries,
    }
    
    # Add GPU queries if cluster was found - use correct metrics based on GPU vendor
    if cluster_name:
        gpu_queries = {}
        
        for metric_key, prometheus_metric in gpu_metric_map.items():
            # Handle metrics that already have labels (like gpu_clock{clock_type="..."})
            if "{" in prometheus_metric:
                # Insert cluster label into existing label set
                base_metric, labels = prometheus_metric.split("{", 1)
                labels = labels.rstrip("}")
                gpu_queries[metric_key] = f'{base_metric}{{cluster="{cluster_name}",{labels}}}'
            else:
                gpu_queries[metric_key] = f'{prometheus_metric}{{cluster="{cluster_name}"}}'
        
        metric_queries.update(gpu_queries)
    
    # STEP 1: Identify active GPUs based on GPU utilization (if TP is known)
    # This ensures all GPU metrics use the same GPU IDs
    identified_active_gpus = None
    
    if needs_gpu and tp_value and cluster_name:
        # Query GPU utilization to identify which GPUs are actually being used
        # Use correct metric based on GPU vendor
        gpu_util_metric = "gpu_gfx_activity" if accelerator_vendor == "amd" else "DCGM_FI_DEV_GPU_UTIL"
        
        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            try:
                url = f"{settings.GRAFANA_URL}/api/datasources/uid/{settings.GRAFANA_DATASOURCE_UID}/resources/api/v1/query_range"
                headers = {
                    "Authorization": f"Bearer {settings.GRAFANA_API_TOKEN}",
                    "Content-Type": "application/json",
                }
                
                params = {
                    "query": f'{gpu_util_metric}{{cluster="{cluster_name}"}}',
                    "start": start_time,
                    "end": end_time,
                    "step": "60",
                }
                
                response = await client.get(url, params=params, headers=headers)
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get("status") == "success" and data.get("data", {}).get("result"):
                        # Analyze GPU activity from utilization metric
                        gpu_activity = {}
                        for series in _deduplicate_prometheus_replicas(data["data"]["result"]):
                            gpu_id = _gpu_identity(series["metric"])
                            if gpu_id is not None and series["values"]:
                                activity_score = sum(value > 0 for _, value in series["values"])
                                gpu_activity[gpu_id] = max(gpu_activity.get(gpu_id, 0), activity_score)

                        # Sort by activity and take top TP GPUs
                        if gpu_activity:
                            sorted_gpus = sorted(gpu_activity.items(), key=lambda x: x[1], reverse=True)
                            identified_active_gpus = [gpu_id for gpu_id, _ in sorted_gpus[:tp_value]]
            except Exception:
                # If we can't identify active GPUs, we'll fall back to the old behavior
                pass
    
    # Query Grafana API for requested metrics
    results = {}
    errors = []
    
    # Track actual data time range (min/max timestamps found in data)
    actual_start_time = None
    actual_end_time = None
    
    async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
        for metric_name in metrics:
            if metric_name not in metric_queries:
                reason = "cluster could not be resolved" if metric_name in gpu_metric_map else "unknown metric"
                errors.append(f"{metric_name}: {reason}")
                continue
            
            query = metric_queries[metric_name]
            is_latency = metric_name in latency_queries
            query_start = start_unix + latency_lookback if is_latency else start_unix
            
            try:
                # Query Prometheus via Grafana datasource proxy API
                # Correct endpoint format: /api/datasources/uid/{uid}/resources/...
                url = f"{settings.GRAFANA_URL}/api/datasources/uid/{settings.GRAFANA_DATASOURCE_UID}/resources/api/v1/query_range"
                
                # Calculate appropriate step size to avoid "exceeded maximum resolution" error
                # Grafana limits to 11,000 points per series
                # For typical benchmark runs (1-2 hours), use 1 minute resolution
                params = {
                    "query": query,
                    "start": query_start,
                    "end": end_unix,
                    "step": str(_SAMPLING_STEP_SECONDS),
                }
                
                headers = {
                    "Authorization": f"Bearer {settings.GRAFANA_API_TOKEN}",
                    "Content-Type": "application/json",
                }
                
                response = await client.get(url, params=params, headers=headers)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if data.get("status") == "success" and data.get("data", {}).get("result"):
                        is_gpu_metric = metric_name.startswith("gpu_")
                        is_preemption_counter = metric_name == "vllm_preemptions"
                        logical_series = _deduplicate_prometheus_replicas(
                            data["data"]["result"], fill_gaps=not is_preemption_counter,
                        )
                        active_gpus = []
                        missing_gpus = []
                        absent_series = 0
                        unidentified_gpus = 0
                        if is_gpu_metric and tp_value:
                            series_by_gpu = {}
                            for item in logical_series:
                                gpu_id = _gpu_identity(item["metric"])
                                series_by_gpu.setdefault(gpu_id, []).append(item)

                            expected_gpus = identified_active_gpus
                            if expected_gpus is None:
                                # Without utilization, retain the activity-based
                                # fallback for identified GPUs in this metric.
                                candidates = [gpu_id for gpu_id in series_by_gpu if gpu_id is not None]
                                expected_gpus = sorted(
                                    candidates,
                                    key=lambda gpu_id: sum(
                                        value > 0
                                        for item in series_by_gpu[gpu_id]
                                        for _, value in item["values"]
                                    ),
                                    reverse=True,
                                )[:tp_value]
                            unidentified_gpus = max(0, tp_value - len(expected_gpus))
                            absent_series = sum(gpu_id not in series_by_gpu for gpu_id in expected_gpus)
                            for gpu_id in expected_gpus:
                                if any(item["values"] for item in series_by_gpu.get(gpu_id, ())):
                                    active_gpus.append(gpu_id)
                                else:
                                    missing_gpus.append(gpu_id)
                            if expected_gpus:
                                logical_series = [
                                    item for gpu_id in expected_gpus
                                    for item in series_by_gpu.get(gpu_id, ())
                                ]

                        metric_data = [
                            {"timestamp": timestamp, "value": value, "labels": item["metric"]}
                            for item in logical_series
                            for timestamp, value in item["values"]
                        ]
                        # Calculate summary statistics
                        if not metric_data:
                            errors.append(f"{metric_name}: No usable data points found")
                            continue
                        if is_preemption_counter:
                            increase = _counter_increase(logical_series)
                            if increase is None:
                                errors.append(f"{metric_name}: At least two counter samples per series are required")
                                continue
                            summary = {"total_increase": int(increase), "data_points": len(metric_data)}
                        else:
                            values = [point["value"] for point in metric_data]
                            values.sort()
                            n = len(values)
                            precision = 6 if is_latency else 2
                            
                            summary = {
                                "min": round(min(values), precision),
                                "max": round(max(values), precision),
                                "avg": round(sum(values) / n, precision),
                                "p50": round(values[int(n * 0.5)], precision),
                                "p95": round(values[int(n * 0.95)], precision),
                                "p99": round(values[int(n * 0.99)] if n >= 100 else values[-1], precision),
                                "data_points": n,
                            }
                            
                            # Add GPU filtering note for DCGM metrics
                            if is_gpu_metric and active_gpus:
                                gpu_list = sorted(active_gpus, key=str)
                                summary["active_gpus"] = gpu_list
                                # Indicate if GPUs were identified from utilization or from this metric
                                source = "identified from GPU utilization" if identified_active_gpus is not None else "filtered by activity"
                                summary["gpu_note"] = f"Statistics from GPU(s): {gpu_list} (TP={tp_value}, {source})" if tp_value else f"Statistics from GPU(s): {gpu_list}"
                        metric_start = min(point["timestamp"] for point in metric_data)
                        metric_end = max(point["timestamp"] for point in metric_data)
                        actual_start_time = metric_start if actual_start_time is None else min(actual_start_time, metric_start)
                        actual_end_time = metric_end if actual_end_time is None else max(actual_end_time, metric_end)
                        coverage = _sample_coverage(
                            logical_series, query_start, end_unix,
                            missing_series=absent_series + unidentified_gpus,
                        )
                        if is_gpu_metric and tp_value:
                            coverage["missing_gpus"] = sorted(missing_gpus, key=str)
                            coverage["unidentified_gpus"] = unidentified_gpus
                        results[metric_name] = {
                            "summary": summary,
                            "total_points": len(metric_data),
                            "coverage": coverage,
                            "sample_points": [
                                {**point, "timestamp": datetime.fromtimestamp(point["timestamp"]).isoformat()}
                                for point in metric_data[:5]
                            ],
                        }
                        unit = _VLLM_METRIC_UNITS.get(metric_name) or _GPU_METRIC_UNITS.get(metric_name)
                        if metric_name in {"gpu_memory_used", "gpu_memory_free"}:
                            unit = _GPU_MEMORY_UNITS[accelerator_vendor]
                        if unit is not None:
                            results[metric_name]["unit"] = unit
                        if is_latency:
                            observation = (
                                "inter-token latency" if metric_name == "vllm_inter_token_latency_avg"
                                else "per-request latency"
                            )
                            results[metric_name]["summary_basis"] = (
                                f"Sampled {latency_lookback}-second rolling averages of {observation} "
                                "within the selected window."
                            )
                        elif metric_name == "vllm_request_rate":
                            results[metric_name]["summary_basis"] = (
                                "Rolling five-minute request rate. Early samples can include activity "
                                "before the selected window."
                            )
                        elif is_preemption_counter:
                            results[metric_name]["summary_basis"] = "Observed counter increase from first to last sample per series, accounting for visible resets."
                    else:
                        errors.append(f"{metric_name}: No data found")
                else:
                    errors.append(f"{metric_name}: HTTP {response.status_code} - {response.text[:200]}")
            
            except Exception as e:
                errors.append(f"{metric_name}: {str(e)}")
    
    if not results:
        return {
            "status": "error",
            "message": f"No requested Grafana metrics could be retrieved. {'; '.join(errors)}",
            "deployment_uuid": deployment_uuid,
            "accelerator": accelerator,
            "accelerator_vendor": accelerator_vendor,
            "cluster": cluster_name,
            "time_range_expected": {
                "start": start_time,
                "end": end_time,
                "start_iso": datetime.fromtimestamp(int(start_time)).isoformat(),
                "end_iso": datetime.fromtimestamp(int(end_time)).isoformat(),
            },
            "errors": errors,
            "note": cluster_note,
        }

    # Count vLLM vs GPU metrics
    vllm_count = sum(1 for k in results.keys() if k.startswith("vllm_"))
    gpu_count = sum(1 for k in results.keys() if k.startswith("gpu_"))
    
    message_parts = []
    if vllm_count > 0:
        message_parts.append(f"{vllm_count} vLLM metrics")
    if gpu_count > 0:
        vendor_label = "ROCm" if accelerator_vendor == "amd" else "DCGM"
        message_parts.append(f"{gpu_count} {vendor_label} GPU metrics")
    
    # Convert actual timestamps to ISO format
    actual_start_iso = datetime.fromtimestamp(actual_start_time).isoformat() if actual_start_time else None
    actual_end_iso = datetime.fromtimestamp(actual_end_time).isoformat() if actual_end_time else None
    
    # Check if data range differs from expected range
    expected_start_iso = datetime.fromtimestamp(int(start_time)).isoformat()
    expected_end_iso = datetime.fromtimestamp(int(end_time)).isoformat()
    
    complete = not errors and all(metric["coverage"]["missing_points"] == 0 for metric in results.values())

    return {
        "status": "success",
        "deployment_uuid": deployment_uuid,
        "accelerator": accelerator,
        "accelerator_vendor": accelerator_vendor,
        "cluster": cluster_name,
        "model": model_name,
        "version": version,
        "profile": selected_profile,
        "sampling_step_seconds": _SAMPLING_STEP_SECONDS,
        "tensor_parallelism": {
            "tp": tp_value,
            "note": f"Using {tp_value} GPU(s)" if tp_value else "TP value not available"
        },
        "time_range_expected": {
            "start": start_time,
            "end": end_time,
            "start_iso": expected_start_iso,
            "end_iso": expected_end_iso,
            "note": "Requested window, defaulting to the benchmark timestamps in the CSV"
        },
        "time_range_actual": {
            "start": str(int(actual_start_time)) if actual_start_time else None,
            "end": str(int(actual_end_time)) if actual_end_time else None,
            "start_iso": actual_start_iso,
            "end_iso": actual_end_iso,
            "note": "Actual time range of data found in Grafana"
        },
        "data_completeness": {
            "complete": complete,
            "note": (
                "Every summarized series covers its requested sampling grid."
                if complete else "One or more requested metrics or sampling points are missing."
            ),
        },
        "metrics": results,
        "errors": errors if errors else None,
        "message": f"Successfully retrieved {' and '.join(message_parts)} for deployment {deployment_uuid} on {accelerator} ({accelerator_vendor.upper()})" + (f" (TP={tp_value}, {tp_value} GPU(s) used)" if tp_value and gpu_count > 0 else ""),
        "note": cluster_note,
    }

