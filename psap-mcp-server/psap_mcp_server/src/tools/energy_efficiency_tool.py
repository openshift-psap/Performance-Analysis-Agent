"""Calculate energy efficiency for GPU inference benchmarks.

Computes GPU energy consumption (kWh) and energy-per-token efficiency (Wh/1M tokens)
by fetching real GPU power data from Grafana/Prometheus. Falls back to estimated
power values when Grafana data is unavailable.
"""

import asyncio
from math import isfinite
from typing import Any, Dict, Optional

import pandas as pd

from psap_mcp_server.src.tools.benchmark_row_selection import (
    benchmark_run_ids,
    run_configuration_columns,
    select_latest_run_rows,
)
from psap_mcp_server.src.tools.grafana_metrics_tool import query_grafana_metrics
from psap_mcp_server.src.tools.performance_data_loader import load_rhaiis_data
from psap_mcp_server.src.tools.profile_utils import parse_profile
from psap_mcp_server.utils.pylogger import get_python_logger

logger = get_python_logger()

# Fallback average inference power per GPU (kW) when Grafana data is unavailable
FALLBACK_GPU_POWER_KW = {
    "H200": 0.475,
    "MI300X": 0.525,
}
DEFAULT_FALLBACK_POWER_KW = 0.400

# Per-concurrency benchmark duration changed from 600s to 450s starting RHAIIS 3.4
_CONCURRENCY_DURATION_SECONDS_DEFAULT = 600
_CONCURRENCY_DURATION_SECONDS_V34 = 450
_V34_THRESHOLD = (3, 4)


def _concurrency_duration_seconds(version: str) -> int:
    """Return per-concurrency benchmark duration based on RHAIIS version.

    RHAIIS 3.4+ uses 450s per concurrency level; earlier versions use 600s.
    """
    try:
        numeric_part = version.split("RHAIIS-", 1)[1] if "RHAIIS-" in version else version
        segments = numeric_part.split("-")[0].split(".")
        major_minor = (int(segments[0]), int(segments[1]))
        if major_minor >= _V34_THRESHOLD:
            return _CONCURRENCY_DURATION_SECONDS_V34
    except (IndexError, ValueError):
        pass
    return _CONCURRENCY_DURATION_SECONDS_DEFAULT


def _parse_profile_tokens(profile: str):
    """Parse a profile into decimal prompt/output token counts."""
    try:
        return parse_profile(profile)
    except (ValueError, AttributeError):
        return None, None


async def _get_gpu_power_from_grafana(
    deployment_uuid: str, profile: Optional[str] = None,
) -> Optional[float]:
    """Query Grafana for average GPU power (watts) for a workload window.

    Returns average power per GPU in watts, or None if unavailable.
    """
    try:
        result = await query_grafana_metrics(
            deployment_uuid=deployment_uuid,
            profile=profile,
            metrics=["gpu_power_usage"],
        )
        if result.get("status") != "success":
            return None

        power_data = result.get("metrics", {}).get("gpu_power_usage", {})
        if power_data.get("coverage", {}).get("missing_points") != 0:
            return None
        summary = power_data.get("summary", {})
        avg_power = summary.get("avg")
        if avg_power is not None and isfinite(avg_power) and avg_power > 0:
            return float(avg_power)
    except Exception as e:
        logger.debug(f"Grafana power query failed for {deployment_uuid}: {e}")
    return None


async def calculate_energy_efficiency(
    accelerator: Optional[str] = None,
    model: Optional[str] = None,
    version: Optional[str] = None,
    profile: Optional[str] = None,
    top_n: int = 10,
    offset: int = 0,
) -> Dict[str, Any]:
    """Calculate energy efficiency (energy per million tokens) for GPU inference benchmarks.

    Fetches real GPU power consumption from Grafana/Prometheus metrics and combines
    it with benchmark throughput data to compute energy efficiency. Falls back to
    estimated power values when Grafana data is unavailable (e.g., outside retention window).

    TOOL_NAME=calculate_energy_efficiency
    DISPLAY_NAME=Calculate Energy Efficiency for GPU Inference
    USECASE=Calculate GPU energy consumption (kWh) and energy per million tokens (Wh) using measured GPU power from Grafana metrics
    INSTRUCTIONS=1. Optionally filter by accelerator, model, version, and profile, 2. Tool fetches GPU power from Grafana for each benchmark group, 3. Returns energy metrics ranked by efficiency (lowest Wh/1M tokens first)
    INPUT_DESCRIPTION=accelerator/model/version/profile (optional): Filters; top_n (int): Page size (max 25); offset (int): Page offset
    OUTPUT_DESCRIPTION=Dictionary with energy analysis per configuration including GPU power (kW), total energy (kWh), energy per 1M tokens (Wh), and whether power was measured from Grafana or estimated
    EXAMPLES=calculate_energy_efficiency(accelerator="H200", version="RHAIIS-3.2.5"), calculate_energy_efficiency(model="Llama-3.3-70B", profile="1k/1k"), calculate_energy_efficiency(accelerator="MI300X", profile="512/2k", top_n=5)
    PREREQUISITES=RHAIIS performance data with throughput metrics; Grafana access for measured GPU power (optional, falls back to estimates)
    RELATED_TOOLS=calculate_cost_efficiency, query_grafana_metrics

    Args:
        accelerator: Filter by accelerator type (e.g., "H200", "MI300X")
        model: Filter by model name (partial match)
        version: Filter by RHAIIS version (exact match, case-insensitive)
        profile: Workload profile as ISL/OSL (e.g., "1k/1k", "512/2k", "8k/1k")
        top_n: Number of results to return (default 10)

    Returns:
        Dictionary containing:
        - status: success/error
        - energy_analysis: List of configurations with energy metrics
        - most_efficient: Configuration with lowest energy per 1M tokens
        - statistics: Aggregate stats across all configurations
        - filters_applied: Filters that were used
    """
    try:
        if top_n < 1 or offset < 0:
            return {"status": "error", "message": "top_n must be positive and offset must be non-negative"}
        page_size = min(top_n, 25)
        df = await asyncio.to_thread(load_rhaiis_data)
        if df is None:
            return {
                "status": "error",
                "error": "Failed to load performance data",
                "message": "Could not load RHAIIS data file",
            }

        filtered_df = df.copy()
        filters_applied = {}

        if accelerator:
            filtered_df = filtered_df[
                filtered_df["accelerator"].str.contains(accelerator, case=False, na=False)
            ]
            filters_applied["accelerator"] = accelerator

        if model:
            filtered_df = filtered_df[
                filtered_df["model"].str.contains(model, case=False, na=False)
            ]
            filters_applied["model"] = model

        if version:
            filtered_df = filtered_df[
                filtered_df["version"].str.lower() == version.lower()
            ]
            filters_applied["version"] = version

        if profile:
            if "prompt toks" in filtered_df.columns and "output toks" in filtered_df.columns:
                prompt_tokens, output_tokens = _parse_profile_tokens(profile)
                if prompt_tokens is not None and output_tokens is not None:
                    filtered_df = filtered_df[
                        (filtered_df["prompt toks"] == prompt_tokens)
                        & (filtered_df["output toks"] == output_tokens)
                    ]
                    filters_applied["profile"] = profile

        filtered_df = select_latest_run_rows(filtered_df)

        if filtered_df.empty:
            return {
                "status": "success",
                "energy_analysis": [],
                "filters_applied": filters_applied,
                "message": "No results found matching the specified filters",
            }

        # Determine concurrency column
        if "intended_concurrency" in filtered_df.columns:
            concurrency_col = "intended_concurrency"
        elif "intended concurrency" in filtered_df.columns:
            concurrency_col = "intended concurrency"
        elif "measured concurrency" in filtered_df.columns:
            concurrency_col = "measured concurrency"
        else:
            concurrency_col = None

        energy_results = []
        valid_configs = filtered_df.dropna(subset=["model", "accelerator", "TP"])
        valid_configs = valid_configs.assign(_energy_run_id=benchmark_run_ids(valid_configs))
        columns = [*run_configuration_columns(valid_configs), "_energy_run_id"]
        groups = valid_configs.groupby(columns, dropna=False)

        def workload_profile(row) -> Optional[str]:
            prompt, output = row.get("prompt toks"), row.get("output toks")
            return f"{int(prompt)}/{int(output)}" if pd.notna(prompt) and pd.notna(output) else None

        configurations = []
        power_keys = {}
        for _, group in groups:
            if concurrency_col:
                duplicate = group[concurrency_col].notna() & group.duplicated(concurrency_col, keep="last")
                group = group.loc[~duplicate]
            profile_key = workload_profile(group.iloc[0])
            uuids = group.get("uuid", pd.Series(None, index=group.index))
            keys = [
                (str(uuid).strip(), profile_key) if pd.notna(uuid) and str(uuid).strip() else None
                for uuid in uuids
            ]
            configurations.append((group, profile_key, keys))
            power_keys.update(dict.fromkeys(key for key in keys if key is not None))

        grafana_slots = asyncio.Semaphore(4)

        async def fetch_power(uuid: str, workload: Optional[str]) -> Optional[float]:
            async with grafana_slots:
                return await _get_gpu_power_from_grafana(uuid, workload)

        measured_watts = dict(zip(
            power_keys,
            await asyncio.gather(*(fetch_power(*key) for key in power_keys)),
        ))

        for group, grp_profile, keys in configurations:
            row = group.iloc[0]
            grp_model, grp_acc = row["model"], row["accelerator"]
            gpu_count = int(row["TP"])
            grp_version = str(row["version"]) if pd.notna(row.get("version")) else ""

            num_concurrencies = len(group)
            seconds_per_concurrency = _concurrency_duration_seconds(grp_version)
            runtime_seconds = num_concurrencies * seconds_per_concurrency
            runtime_minutes = runtime_seconds / 60
            runtime_hours = runtime_seconds / 3600

            estimate_kw = next(
                (power for name, power in FALLBACK_GPU_POWER_KW.items() if name in str(grp_acc)),
                DEFAULT_FALLBACK_POWER_KW,
            )
            interval_power = [measured_watts.get(key) for key in keys]
            measured_intervals = sum(power is not None for power in interval_power)
            if measured_intervals == num_concurrencies:
                power_source = "grafana"
            elif measured_intervals:
                power_source = "mixed"
            else:
                power_source = "fallback_estimate"
            measured_uuids = sorted({
                key[0] for key, power in zip(keys, interval_power)
                if key is not None and power is not None
            })

            sum_gpu_kw = sum(power / 1000 if power is not None else estimate_kw for power in interval_power)
            gpu_power_kw = sum_gpu_kw / num_concurrencies
            total_power_kw = gpu_power_kw * gpu_count
            total_energy_kwh = sum_gpu_kw * gpu_count * seconds_per_concurrency / 3600

            avg_throughput = 0.0
            total_tokens = 0.0
            energy_per_1m_tokens = None
            if "output_tok/sec" in group.columns:
                throughput = pd.to_numeric(group["output_tok/sec"], errors="coerce")
                if throughput.notna().all() and throughput.map(isfinite).all():
                    avg_throughput = float(throughput.mean())
                    total_tokens = float(throughput.sum()) * seconds_per_concurrency
                    if total_tokens > 0:
                        energy_per_1m_tokens = (total_energy_kwh * 1e9) / total_tokens

            model_short = grp_model.split("/")[-1] if "/" in grp_model else grp_model

            energy_results.append({
                "model": grp_model,
                "model_short": model_short,
                "accelerator": grp_acc,
                "version": grp_version,
                "profile": grp_profile,
                "tp": gpu_count,
                "num_concurrencies": num_concurrencies,
                "seconds_per_concurrency": seconds_per_concurrency,
                "benchmark_duration_minutes": round(runtime_minutes, 1),
                "benchmark_duration_hours": round(runtime_hours, 2),
                "avg_gpu_power_kw": round(gpu_power_kw, 4),
                "total_power_draw_kw": round(total_power_kw, 4),
                "total_energy_kwh": round(total_energy_kwh, 4),
                "avg_throughput_tok_per_sec": round(float(avg_throughput), 2) if avg_throughput > 0 else None,
                "total_tokens_generated": int(total_tokens) if total_tokens > 0 else None,
                "energy_per_1m_tokens_wh": round(float(energy_per_1m_tokens), 2) if energy_per_1m_tokens else None,
                "power_data_source": power_source,
                "deployment_uuid_used": measured_uuids[0] if len(measured_uuids) == 1 else None,
                "deployment_uuids_used": measured_uuids,
            })

        if not energy_results:
            return {
                "status": "success",
                "energy_analysis": [],
                "filters_applied": filters_applied,
                "message": "No energy data could be calculated for the filtered results",
            }

        # Separate results with and without efficiency data for sorting
        with_efficiency = [r for r in energy_results if r["energy_per_1m_tokens_wh"] is not None]
        without_efficiency = [r for r in energy_results if r["energy_per_1m_tokens_wh"] is None]
        with_efficiency.sort(key=lambda x: x["energy_per_1m_tokens_wh"])

        sorted_results = with_efficiency + without_efficiency
        top_results = sorted_results[offset : offset + page_size]

        most_efficient = with_efficiency[0] if with_efficiency else None

        all_efficiency_values = [r["energy_per_1m_tokens_wh"] for r in with_efficiency]
        all_energy_values = [r["total_energy_kwh"] for r in energy_results]
        grafana_count = sum(1 for r in energy_results if r["power_data_source"] == "grafana")

        mixed_count = sum(1 for r in energy_results if r["power_data_source"] == "mixed")
        estimated_count = len(energy_results) - grafana_count - mixed_count

        statistics = {
            "total_configurations": len(energy_results),
            "results_shown": len(top_results),
            "offset": offset,
            "next_offset": offset + len(top_results) if offset + len(top_results) < len(sorted_results) else None,
            "grafana_measured_count": grafana_count,
            "fallback_estimated_count": estimated_count,
            "mixed_power_count": mixed_count,
            "lowest_energy_per_1m_tokens_wh": min(all_efficiency_values) if all_efficiency_values else None,
            "highest_energy_per_1m_tokens_wh": max(all_efficiency_values) if all_efficiency_values else None,
            "avg_energy_per_1m_tokens_wh": round(sum(all_efficiency_values) / len(all_efficiency_values), 2) if all_efficiency_values else None,
            "lowest_total_energy_kwh": min(all_energy_values) if all_energy_values else None,
            "highest_total_energy_kwh": max(all_energy_values) if all_energy_values else None,
        }

        logger.info(
            f"Calculated energy efficiency for {len(energy_results)} configurations "
            f"({grafana_count} from Grafana, {estimated_count} estimated, {mixed_count} mixed)"
        )

        return {
            "status": "success",
            "energy_analysis": top_results,
            "most_efficient": most_efficient,
            "statistics": statistics,
            "filters_applied": filters_applied,
            "message": f"Energy efficiency calculated for {len(top_results)} configurations",
        }

    except Exception as e:
        logger.error(f"Error calculating energy efficiency: {e}")
        return {
            "status": "error",
            "error": str(e),
            "message": "Failed to calculate energy efficiency",
        }
