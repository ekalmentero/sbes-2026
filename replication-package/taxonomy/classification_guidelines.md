# Classification Guidelines

Classify based on the **primary concern** of the issue, not on incidental
keyword matches. An issue is relevant if its main purpose is to report or
request improvement of energy, resource usage, or performance.

---

## Categories

| Category | Use when the issue is primarily about... |
|---|---|
| `memory_consumption` | Memory leaks, heap growth, OOM, RAM exhaustion |
| `cpu_consumption` | High CPU %, CPU spikes, busy-wait, pegged core |
| `energy_power_usage` | Energy, battery drain, power draw, watt, carbon — explicitly |
| `computational_overhead` | Unnecessary work: bottleneck, hot path, lock contention, redundant computation |
| `responsiveness_degradation` | Slow, laggy, hangs, freezes — no version comparison |
| `io_network_overhead` | Redundant network calls, N+1 queries, bandwidth waste, connection leaks |
| `general_resource_waste` | Resource waste not fitting any specific category above (last resort) |
| `performance_regression` | Slowdown **compared to a previous version** |
| `latency_response_time` | Measured latency: p99, response time, TTFB, tail latency |
| `profiling_benchmarking` | Profiling tools or benchmarks as the primary subject |
| `not_relevant` | Keyword matched incidentally; issue is about correctness, compatibility, or UI |

---

## Key Distinctions

**cpu_consumption vs computational_overhead**
Use `cpu_consumption` for "CPU is 100%". Use `computational_overhead`
for "this method runs 10,000 times when it should run once".

**responsiveness_degradation vs performance_regression**
If there is a version comparison ("after upgrading to v2") →
`performance_regression`. If not → `responsiveness_degradation`.

**profiling_benchmarking vs other categories**
If a benchmark reveals a memory leak → `memory_consumption`.
Use `profiling_benchmarking` only when measurement itself is the
primary subject of the issue.

---

## not_relevant — Common Patterns

- Correctness bugs that mention memory or performance incidentally
- Support questions ("How do I reduce memory usage?")
- Environment complaints ("works on my machine")
- Flaky tests or CI timeouts
- Feature requests unrelated to efficiency

---

## Boundary Cases

| Situation | Decision |
|---|---|
| Feature request motivated by performance | relevant |
| Issue closed as "not planned" | classify by content, ignore resolution |
| Issue phrased as question but reports a measured problem | relevant |
| LLM used `profiling_benchmarking` but no profiling tool mentioned | reassign to most specific category |

---

## Agreement

These guidelines were applied to 208 issues.
Agreement with LLM: 78.8% — Cohen's κ = 0.746 (substantial).
Main disagreement: LLM over-applied `profiling_benchmarking` (LLM: 70, researcher: 45).
In all disagreements the researcher's label was used as the final classification.
