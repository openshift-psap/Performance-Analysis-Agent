"""Tool to compare vLLM and DCGM metrics between two benchmark runs."""

import asyncio
from typing import Any, Dict, List, Optional

import pandas as pd

from .benchmark_row_selection import select_latest_run_rows
from .grafana_metrics_tool import query_grafana_metrics
from .performance_data_loader import load_rhaiis_data
from .profile_utils import parse_profile


def _run_info(data: dict, uuid: str) -> dict:
    return {
        "uuid": uuid,
        "model": data.get("model"),
        "version": data.get("version"),
        "profile": data.get("profile"),
        "cluster": data.get("cluster"),
        "time_range": data.get("time_range_expected"),
        "time_range_actual": data.get("time_range_actual"),
        "data_completeness": data.get("data_completeness"),
        "metrics_available": sorted(data.get("metrics", {})),
        "errors": data.get("errors") or (
            [data["message"]] if data.get("status") != "success" and data.get("message") else None
        ),
    }


async def compare_grafana_metrics(
    run1_uuid: Optional[str] = None,
    run2_uuid: Optional[str] = None,
    run1_model: Optional[str] = None,
    run1_version: Optional[str] = None,
    run1_accelerator: Optional[str] = None,
    run1_profile: Optional[str] = None,
    run2_model: Optional[str] = None,
    run2_version: Optional[str] = None,
    run2_accelerator: Optional[str] = None,
    run2_profile: Optional[str] = None,
    metrics: Optional[List[str]] = None,
    metric_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare vLLM and DCGM metrics between two benchmark runs.
    
    TOOL_NAME=compare_grafana_metrics
    DISPLAY_NAME=Compare Grafana Metrics Between Runs
    USECASE=Compare GPU utilization, temperature, power, and vLLM metrics between two different benchmark runs
    INSTRUCTIONS=Use matched baseline and current deployment UUIDs and pass run1_profile and run2_profile for the workload being compared. For queueing/cache pressure, use metric_type='vllm' and metrics=['vllm_kv_cache_usage', 'vllm_requests_running', 'vllm_requests_waiting']. Check coverage and query errors for both runs before drawing conclusions.
    INPUT_DESCRIPTION=run1_uuid/run2_uuid (str, optional): Deployment UUIDs; run1_profile/run2_profile (str, optional): Input/output workload such as 8k/800, including when UUIDs are supplied; run1_model/version/accelerator and run2_model/version/accelerator (str, optional): Configuration when UUID is unknown; metrics (list, optional): Specific metrics to compare; metric_type (str, optional): 'dcgm', 'vllm', or 'both'
    OUTPUT_DESCRIPTION=Dictionary with comparison of metrics between the two runs, including differences and percentage changes
    
    Args:
        run1_uuid: UUID of the first benchmark run
        run2_uuid: UUID of the second benchmark run
        run1_model: Model name for first run (if UUID not provided)
        run1_version: Version for first run (if UUID not provided)
        run1_accelerator: Accelerator for first run (if UUID not provided)
        run1_profile: Workload profile for the first run, with or without its UUID.
        run2_model: Model name for second run (if UUID not provided)
        run2_version: Version for second run (if UUID not provided)
        run2_accelerator: Accelerator for second run (if UUID not provided)
        run2_profile: Workload profile for the second run, with or without its UUID.
        metrics: List of specific metrics to compare (optional)
        metric_type: Type of metrics to compare - 'dcgm' for GPU metrics only, 'vllm' for vLLM metrics only, 'both' for all metrics (default: 'both')
        
    Returns:
        Dictionary containing:
        - status: 'success' or 'error'
        - run1_info: Information about first run
        - run2_info: Information about second run
        - comparison: Detailed comparison of metrics
        - summary: High-level summary of differences
    """
    
    try:
        metric_type = (metric_type or "both").strip().lower()
        if metric_type not in {"vllm", "dcgm", "both"}:
            return {"status": "error", "message": "metric_type must be vllm, dcgm, or both."}
        df = load_rhaiis_data() if not (run1_uuid and run2_uuid) else None
        
        # Helper function to find UUID from parameters
        def find_uuid(model, version, accelerator, profile, run_label):
            if not all([model, version, accelerator, profile]):
                return None, f"Missing parameters for {run_label}. Need model, version, accelerator, and profile."
            
            # Parse profile
            if '/' in profile:
                try:
                    isl, osl = parse_profile(profile)
                except ValueError:
                    return None, f"Invalid profile format for {run_label}: {profile}"
            else:
                return None, f"Invalid profile format for {run_label}: {profile}"
            
            # Filter data
            filtered = df[
                (df['model'].str.contains(model, case=False, na=False)) &
                (df['version'].str.contains(version, case=False, na=False)) &
                (df['accelerator'].str.contains(accelerator, case=False, na=False)) &
                (df['prompt toks'] == isl) &
                (df['output toks'] == osl)
            ]
            
            if len(filtered) == 0:
                return None, f"No data found for {run_label} with the specified parameters."
            
            # Choose the newest benchmark run before checking whether that
            # run has Grafana time metadata. Do not silently fall back to an
            # older run just because it has more complete metrics metadata.
            latest_runs = select_latest_run_rows(filtered)
            valid_runs = latest_runs[
                pd.notna(latest_runs['uuid']) &
                pd.notna(latest_runs['guidellm_start_time_ms']) &
                pd.notna(latest_runs['guidellm_end_time_ms'])
            ]
            
            if len(valid_runs) == 0:
                return None, f"No Grafana data available for {run_label}. The run exists but doesn't have GPU metrics."
            
            valid_runs = valid_runs.sort_values(
                "guidellm_start_time_ms", ascending=True, na_position="first"
            )
            return valid_runs.iloc[-1]["uuid"], None
        
        # Get UUIDs for both runs
        if not run1_uuid:
            run1_uuid, error = find_uuid(run1_model, run1_version, run1_accelerator, run1_profile, "Run 1")
            if error:
                return {
                    "status": "error",
                    "message": error
                }
        
        if not run2_uuid:
            run2_uuid, error = find_uuid(run2_model, run2_version, run2_accelerator, run2_profile, "Run 2")
            if error:
                return {
                    "status": "error",
                    "message": error
                }
        
        # Query Grafana metrics for both runs
        run1_data, run2_data = await asyncio.gather(
            query_grafana_metrics(
                deployment_uuid=run1_uuid, metrics=metrics, metric_type=metric_type, profile=run1_profile,
            ),
            query_grafana_metrics(
                deployment_uuid=run2_uuid, metrics=metrics, metric_type=metric_type, profile=run2_profile,
            ),
        )
        run_info = {
            "run1_info": _run_info(run1_data, run1_uuid),
            "run2_info": _run_info(run2_data, run2_uuid),
        }
        
        if run1_data.get('status') != 'success':
            return {
                "status": "error",
                "message": f"Failed to fetch metrics for Run 1: {run1_data.get('message')}",
                **run_info,
            }
        
        if run2_data.get('status') != 'success':
            return {
                "status": "error",
                "message": f"Failed to fetch metrics for Run 2: {run2_data.get('message')}",
                **run_info,
            }
        
        # Compare metrics
        comparison = {}
        summary = []
        
        run1_metrics = run1_data.get('metrics', {})
        run2_metrics = run2_data.get('metrics', {})
        
        # Find common metrics
        common_metrics = set(run1_metrics.keys()) & set(run2_metrics.keys())
        
        if not common_metrics:
            return {
                "status": "error",
                "message": "No common metrics found between the two runs.",
                **run_info,
            }
        
        for metric_name in sorted(common_metrics):
            run1_metric = run1_metrics[metric_name]
            run2_metric = run2_metrics[metric_name]
            
            run1_summary = run1_metric.get('summary', {})
            run2_summary = run2_metric.get('summary', {})
            
            metric_comparison = {
                "run1": run1_summary,
                "run2": run2_summary,
                "coverage": {"run1": run1_metric.get("coverage"), "run2": run2_metric.get("coverage")},
                "differences": {}
            }
            unit1, unit2 = run1_metric.get("unit"), run2_metric.get("unit")
            if unit1 != unit2:
                metric_comparison["units"] = {"run1": unit1, "run2": unit2}
                metric_comparison["note"] = "Differences unavailable because the units differ."
            elif unit1 is not None:
                metric_comparison["unit"] = unit1
            if "summary_basis" in run1_metric or "summary_basis" in run2_metric:
                metric_comparison["summary_basis"] = {
                    "run1": run1_metric.get("summary_basis"),
                    "run2": run2_metric.get("summary_basis"),
                }
            if unit1 != unit2:
                comparison[metric_name] = metric_comparison
                continue
            precision = 6 if unit1 == "seconds" else 2
            
            # Calculate differences for numerical values
            for stat_key in ['avg', 'min', 'max', 'p50', 'p95', 'p99', 'total_increase']:
                if stat_key in run1_summary and stat_key in run2_summary:
                    val1 = run1_summary[stat_key]
                    val2 = run2_summary[stat_key]
                    
                    if val1 is not None and val2 is not None:
                        diff = val2 - val1
                        pct_change = ((val2 - val1) / val1 * 100) if val1 != 0 else None
                        
                        metric_comparison['differences'][stat_key] = {
                            "absolute_difference": round(diff, precision),
                            "percentage_change": round(pct_change, 2) if pct_change is not None else None,
                            "direction": "increased" if diff > 0 else "decreased" if diff < 0 else "no change"
                        }
            
            comparison[metric_name] = metric_comparison
            
            # Add to summary if there's a significant change in average
            if 'avg' in metric_comparison['differences']:
                avg_diff = metric_comparison['differences']['avg']
                if avg_diff['percentage_change'] is not None and abs(avg_diff['percentage_change']) > 5:
                    # Get versions for clear direction
                    run1_version = run1_data.get('version', 'Run 1')
                    run2_version = run2_data.get('version', 'Run 2')
                    
                    summary.append({
                        "metric": metric_name,
                        "change": f"{avg_diff['direction']} by {abs(avg_diff['percentage_change']):.1f}% (from {run1_version} to {run2_version})",
                        "from_value": run1_summary['avg'],
                        "to_value": run2_summary['avg'],
                        "from_version": run1_version,
                        "to_version": run2_version
                    })
        
        return {
            "status": "success",
            **run_info,
            "comparison": comparison,
            "summary": summary,
            "message": f"Successfully compared {len(comparison)} {metric_type if metric_type else 'all'} metrics between the two runs.",
            "note": "Percentage changes greater than 5% are highlighted in the summary. Changes show the direction from Run 1 to Run 2.",
            "metric_type": metric_type,
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error comparing Grafana metrics: {str(e)}"
        }
