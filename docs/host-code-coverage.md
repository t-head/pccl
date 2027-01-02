# PCCL C++ host coverage on M890P CX8

On `t-head/pccl`, open **Actions → PCCL M890P CX8 host coverage → Run
workflow** and select `main`. This workflow runs only on demand. It does not
change the source-sanity, Daily Full, release, or PR merge workflows.

## Scope and execution

- Generate the **one- and two-node M890P CX8** functional and unit cases from
  the checked-out xTest definitions. Keep the existing validation and transport
  settings. Standalone performance families are excluded: `op_perf_shm`,
  `op_perf_shm_2_rack`, `op_perf_rdma_shm`, `local_register_perf_shm`,
  `symetric_perf_shm`, `copyengine_perf_shm`, and `copyengine_broadcast_shm`.
  Functional cases can still use binaries whose names end in `_perf`.
- Build PCCL once with `HOST_GCOV=1 GCOV=0 DEBUG=0`. Only host C++ is
  instrumented (`-O0` and atomic counters); PPU compiler and release build flags
  are unchanged. Build and stage the test binaries with that library. Run the
  selected cases using the existing xTest executor.
- Run at most two groups concurrently; each requests one or two machines, so
  at most **four 890P CX8 machines** are requested by this workflow at a time.
  Coverage runs share a concurrency group and do not cancel an active run.
  Each execution Job has a five-day limit; cluster queueing and execution
  together have 7,170 minutes, leaving a 30-minute Job margin for overhead.
  This is a per-group limit, not the duration of the whole workflow.
- Only for coverage, raise case deadlines shorter than 30 minutes to 30 minutes.
  Keep the single-node benchmark driver in the xTest executor's process group
  so the executor can terminate its children on timeout. Longer case deadlines
  and multi-node recovery are unchanged. No additional RDMA check is required.
- Store counters separately by run attempt, test group, worker, and local MPI
  rank. Merge compatible raw counters on a GitHub-hosted Ubuntu CPU runner, not
  on a PPU cluster or NAS-dependent report container. The report uses the
  same GNU GCOV tools as the build and gcovr 8.4. A finite `2^46` guard accepts
  the large hit counts observed in instrumented full runs without suppressing
  other GCOV parse errors.

The denominator is PCCL host source under `src/`, excluding PPU device code,
external SDK headers, the bundled DOCA GPUNetIO vendor tree, and code outside
`src/` (including tests and generated build headers). Instrumented execution
times are **not** performance baseline data.

## Artifacts and incomplete runs

Download `pccl-m890p-gcov-<run_id>-<run_attempt>-report` from the run's
**Summary → Artifacts**, extract it, and open `html/index.html`. The archive
also contains Cobertura `coverage.xml`, `gcovr-summary.json`, the overall
`summary.json`, and `case-results.csv` with one row per planned case. A case
without verified results is `NO_RESULT`, not `NOT_RUN` or `PASSED`.

When some tests fail or a group is missing, valid counters from verified groups
can still produce a **partial** report; the workflow does not pass. When there
are no valid counters, the workflow uploads diagnostics instead of a 0%
report. The `-diagnostics` artifact contains reconciliation and merge logs,
plus any merged raw profiles. Jobs retain attempt-scoped NAS data for failed
or partial runs; successful runs clean up their own NAS working directory.
Artifacts are retained for 45 days. Use **Re-run all jobs**, not **Re-run
failed jobs**, to keep the build, selection and counters in the same attempt.

## Experimental evidence

The earlier full matrix [run 46339756404](https://github.com/t-head/pccl/actions/runs/46339756404)
provided usable counters from 17 of 18 groups. The original reporter rejected
large counts; a CPU-only replay with the same source, build notes and a finite
higher guard produced HTML and Cobertura. Targeted retry data from
[run 48318364595](https://github.com/t-head/pccl/actions/runs/48318364595) was
also reconciled and combined offline. Those historical runs are evidence for
the design, not validation of a new end-to-end run on the current `main`.
