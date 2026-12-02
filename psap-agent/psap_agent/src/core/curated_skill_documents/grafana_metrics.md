# Grafana metrics

Use this workflow for GPU/DCGM metrics, GPU utilization, memory, temperature,
power, clock speeds, vLLM request rate, latency, KV-cache usage, or Grafana
links. Load `clarification_and_comparison` first if the target benchmark run is
not exact.

## Retrieve a valid benchmark run first

Use the deployment UUID from the exact benchmark row being explained. If you
have only the configuration, use `query_performance_metrics` to identify the
matching run and check `grafana_available` and `grafana_note`. Repeat runs can
share a configuration and have different UUIDs or time windows.

1. If the required UUID or GuideLLM timestamps are missing, state what is
   missing. A positive availability flag confirms run metadata, and the query
   still needs to check for stored samples.
2. For one run, call `query_grafana_metrics` with the UUID and `profile`.
   For two runs, call `compare_grafana_metrics` once with baseline first and
   current second. Pass `run1_profile` and `run2_profile` even with exact UUIDs
   because one deployment can run multiple workloads. Use input/output token
   counts such as `8k/800`.
3. If multiple windows match, query each run separately with
   `query_grafana_metrics`. Pass the exact row's `grafana_time_range.start_time`
   and `grafana_time_range.end_time` along with its UUID and profile, then compare
   the matching metrics. If the exact window is unavailable, report the ambiguity.

Read single-run statistics from `metrics[metric].summary`. Read paired
statistics from `comparison[metric].run1` and `comparison[metric].run2`, with
their units, coverage, time ranges, and errors. The top-level comparison
`summary` only highlights large changes in averages and omits counter increases.
`sample_points` contains only the first few samples. Do not use it to
reconstruct the time series or compute independent statistics.

## Compare runs

Use `compare_grafana_metrics` for a direct run-to-run comparison. Set
`metric_type='dcgm'` for GPU, utilization, temperature, or power requests;
`metric_type='vllm'` for request-rate, latency, or cache requests; otherwise
use `both`. Pass the exact `metrics` needed to evaluate the hypothesis.

- For KV-cache pressure and queueing, request `vllm_kv_cache_usage`,
  `vllm_requests_running`, and `vllm_requests_waiting` together. Check the average
  and sampled maximum of KV-cache use and waiting requests. The cache gauge
  is a fraction (0.96 means 96%); running requests describe scheduler occupancy
  and do not measure per-step batch size.
- When testing whether queueing or cache pressure contributed to a regression,
  add `vllm_queue_time_avg` and `vllm_preemptions`. Compare the observed
  preemption counter increase and check the sampling coverage before interpreting zero.
- To locate a slowdown, request `vllm_prefill_time_avg` and `vllm_decode_time_avg`
  alongside `vllm_ttft_avg` or `vllm_tpot_avg` as appropriate. The latency
  summaries describe sampled rolling averages. Their percentiles describe those
  averages. For older exporters, request `vllm_inter_token_latency_avg` on both
  runs if available. Compare inter-token latency with the same statistic on the
  other run and keep it separate from per-request TPOT.
- For a GPU utilization hypothesis, start with `gpu_utilization`. Add memory,
  power, or clock metrics when they address a specific question. Check how the
  tool identified the active GPUs before attributing cluster telemetry to a run.
- Check coverage and query errors for both runs. Compare the benchmark window
  for the selected workload by default. Claim behavior at a particular
  concurrency only when its time interval is independently known and the
  telemetry was queried for that interval. For an exact subwindow, use
  `query_grafana_metrics` on each run with the corresponding start and end
  times in Unix seconds. `vllm_request_rate` looks back five minutes at every
  sample. For a concurrency-specific rate, query it separately, starting five
  minutes after the concurrency begins and ending within its interval. If
  the interval leaves no time for this query, report that rate as unavailable.
- Report observations in their units and explain remaining gaps. A sampled
  maximum near capacity does not establish when or for how long saturation
  occurred. When the question is about saturation or queueing, include the
  relevant values even when their averages differ by less than 5%.

## Link to Grafana

After presenting GPU metrics, or when the user asks to view the run in Grafana,
call `generate_grafana_url` with the deployment UUID and include only its
tool-returned URL. The tool selects the appropriate NVIDIA/DCGM or AMD/ROCm
dashboard and benchmark time range automatically. Never construct the URL
yourself.
