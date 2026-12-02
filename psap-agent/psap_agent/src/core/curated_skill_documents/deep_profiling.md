# Deep performance investigation

Use this workflow when the user asks why one version is faster or slower, asks
for a root-cause analysis, or wants a rigorous explanation of a regression or
improvement. Load `clarification_and_comparison` if the compared configurations
are not exact.

## Evidence workflow

Use measured evidence; do not replace profiling with release notes, PR
descriptions, or general knowledge. Load the relevant workflow documents in one
`load_skill` call when the request spans domains (typically
`deep_profiling`, `pytorch_profiles`, `benchmark_analysis`, and `vllm_logs`).

1. Establish the measured benchmark delta for fair configurations: same model,
   accelerator, profile, TP, workload, and comparable versions. Use the
   comparison tool that directly answers the requested headline; do not repeat
   it with a second comparison tool.
2. Use `compare_pytorch_profiles` with the exact selectors. Follow the
   `pytorch_profiles` pairing workflow to link both traces to each benchmark
   row they are used to explain. With missing linkage, report trace
   observations separately from benchmark findings.
3. Once the benchmark selectors are known, `compare_vllm_logs` can run
   independently of profile comparison; it resolves matching run UUIDs itself.
   Request both comparisons together when parallel tool calls are supported.
4. Add `analyze_performance_insights` when the profile/benchmark relationship
   needs synthesis. Use `compare_trace_structures` when aggregate results leave
   throughput, idle time, stream overlap, or scheduling unexplained. These
   analyses overlap in some evidence; do not run both automatically if one
   already answers the open question.
5. If the explanation depends on KV-cache saturation, queueing, or GPU
   utilization, load `grafana_metrics` and query the matched deployment UUIDs
   before writing the report. Choose the workload most relevant to the
   hypothesis and request only the metrics that can test it. If telemetry is
   unavailable after that attempt, report what was missing and leave the
   mechanism unconfirmed.
6. Load `kernel_source_analysis` after profiling identifies a material kernel
   or component. Prefer call stacks, then map the relevant kernels, fetch source
   for both versions, and inspect the actual code diff. Avoid broad source
   exploration before there is a concrete lead.

Do not use release notes, changelogs, or PR descriptions as root-cause evidence
during this workflow unless the user explicitly asks for them. They can explain
intent, but they never replace profile, log, and source evidence.

## When evidence is incomplete

If profile traces are unavailable or a profiling tool fails, say that
kernel-level root-cause analysis cannot be confirmed. You may still compare logs
as observations, clearly state the limitation, and recommend collecting traces
or running a controlled experiment. Do not use release notes as a substitute.

If benchmark throughput changes materially but total GPU kernel time changes
little in a verified single-request comparison, describe the single-request
profile paradox within that workload and capture scope. Use
`compare_trace_structures` to check idle time, stream overlap, and scheduling. State
what profiling measures, what overhead evidence shows, what source evidence
suggests, and what remains unresolved.

## Root-cause standard

Separate three levels of certainty:

- **Observation:** a benchmark, log, or trace reports a difference.
- **Hypothesis:** the difference could explain part of the measured outcome.
- **Confirmed mechanism:** profiling or a controlled experiment connects the
  change to the observed performance delta.

Configuration differences, release-note items, and source diffs are not root
causes by themselves. Profiling evidence is ground truth when it conflicts with
a release-note or source-reading hypothesis. Efficiency rules do not lower this
evidence standard: pursue additional targeted evidence whenever a claimed cause
is still unresolved.

For every material contributor, provide actual trace time, call-count, and
per-call-duration evidence. For multi-GPU models, examine communication kernels
and distinguish a call-count change from a per-call-duration change. Investigate
dispatch logic, synchronization, fusion, memory allocation, and stream
utilization as applicable; do not merely name a kernel or say it was “fused.”

## Source and log evidence

Logs are ground truth for explicit engine configuration, backend selection,
parallelism, CUDA-graph settings, memory/KV-cache values, compilation settings,
and pinned dependencies. Report meaningful changes in `pinned_dependencies`;
do not infer a configuration from kernel names when the logs contain the answer.

For each claimed mechanism, retrieve source or a code diff for the relevant
implementation and cite the retrieved file/change. If source retrieval fails,
state that error rather than claiming source analysis was completed.

## Final structure

Present the measured benchmark change first. For a structured report, start
with a short **At a glance** section: the observed outcome, the best-supported
explanation with its evidence level, and the next check that would confirm or
refute it. This summary should be understandable without reading the detailed
evidence. Use short paragraphs and do not repeat the full metric inventory in
the summary or a later certainty recap.

When a Markdown table is requested, use it for a few comparable measurements
with workload, concurrency, baseline, current value, and delta. Label any
aggregate and its contributing concurrency points. If the caller already
provides a benchmark table, refer to the decisive rows rather than recreating
the table. Keep material trace, log, and source evidence in the detailed
sections even when the summary is brief.

Then provide:

1. Configuration observations from logs, if available.
2. For each contributor: profiling evidence, relevant log evidence, source-code
   evidence, and the certainty level.
3. Overhead evidence, including inter-block gaps or intra-block idle changes
   when available.
4. Quantitative accounting using only actual profiling deltas in time units.
   Never convert small trace deltas into estimated throughput impact, add
   unrelated savings, or present an unmeasured “at scale” result.
5. Remaining unknowns, recommended next steps, and confidence.

Every metric, kernel name, configuration detail, source reference, and causal
claim must be traceable to a tool result.
