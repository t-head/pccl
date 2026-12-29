# On-demand public test lists

This path generates Case inputs in the public `pccl` repository at
workflow prepare time. It uses only the Python standard library and the existing
public CSV consumer; xtest and mmengine are neither installed nor imported.

The original Runner-backed daily definitions were captured from real source
Runners. `test_lists/source-export.json` now records the reviewed alignment with
`pccl_test_suites` revision `1a6706a9d9f17f6aa1458dce51ce5291bc4dd93f`: 9,618
M890P Cases in 38 Suites, per-family source revisions and SHA-256 digests. Its
`maintained_environments` field separately tracks the current public runtime
files. CSV is not an input or output of that publication step.

## Maintained inputs

- `test_lists/op_perf_shm.json`: nine operations and rank layouts for 1/2/4/8
  nodes, producing 54 Cases.
- `test_lists/postsil_daily_shm.json`: operation, algorithm, protocol, dtype,
  size, iteration and layout axes, producing 3,938 combinations plus two
  explicit special Cases.
- `test_lists/postsil_unit_test_shm.json`: 557 direct `collPcclUnitTest`
  combinations, 20 `hggcGraphUnitTest` configurations and one memory-manager
  Case. Redundant source `--devices` combinations are removed; `--auto-detect`
  is removed because public native binaries do not accept it. Three
  `use_ext_kernel` configurations remain explicitly excluded as unsupported.
  The graph names are normalized from the source
  `cudaGraphUnitTest`/`cuda_graph_test_configs` spelling to the public binary
  and directory names.
- `test_lists/postsil_unit_test_810e.json`: the dedicated 810E native unit
  export with 557 `collPcclUnitTest` and 23 supported `hggcGraphUnitTest`
  Cases. `test_lists/all_gather_unit_test_810e.json` adds three all_gather
  configurations. `test_lists/postsil_unit_test_810e_smoke.json` selects one
  collective and one graph Case for two-card PR validation.
- `test_lists/source-export-810e.json`: dedicated 810E source revision,
  per-family and combined row digests, and 122 explicit exclusions: 84
  `p2pBandwidthLatencyTest`, 35 `alltoallvTest`, and three `use_ext_kernel`
  configurations whose public binaries or options are unavailable.
- `test_lists/pccl_fun_rdma_shm.json`: 4,090 multi-node combinations, including
  LL128, 4nics, host, socket and ibsplit variants.
- `test_lists/register_test_shm.json` and
  `test_lists/sanity_m890p_register.json`: register layouts and special groups.
- `test_lists/sym_test_shm.json`, `test_lists/f8_test_shm.json`,
  `test_lists/device_api_shm.json`, `test_lists/local_register_perf_shm.json`,
  `test_lists/symetric_perf_shm.json`, `test_lists/copyengine_perf_shm.json`,
  `test_lists/op_perf_shm_2_rack.json`, `test_lists/op_perf_rdma_shm.json`, and
  `test_lists/commabort_test_shm.json`: the remaining Runner families.
- `test_lists/device_api_810e_eic.json`: the 810E EIC full Device API Perf
  matrix (six single-node and four two-node cases), including GIN types 2 and 17.
- `test_lists/rma_perf_shm.json`: all 57 single-node RMA performance Cases from
  the latest source plan.
- `test_lists/gin_p2p_func_890p.json`, `test_lists/gin_p2p_perf_890p.json`,
  `test_lists/gin_p2p_func_810e.json`, and `test_lists/gin_p2p_perf_810e.json`:
  the platform-specific GIN P2P matrices, with 32 functional and 13 performance
  Cases per platform. Their eight executables are included in the for-test
  bundle. Commands use the public Runner hostfile and invoke bare executable
  names through the rank-local device-wrapper path. The 810E definitions use `PCCL_GIN_TYPE=17` for the EIC
  backend while M890P retains GDAKI type 3. Both `PCCL_GIN_TYPE` and
  `NCCL_GIN_TYPE` are 17 for 810E EIC.
  The 890L source variants remain outside the current GitHub platform matrix.
- `test_lists/copyengine_broadcast_shm.json`: the M890P CX8 single-node CE
  Broadcast cases at 2, 4, and 8 ranks. This definition is not used on 810E EIC.
- `test_lists/suites.json`: Plan/Suite identity, nodes, cards, timeout and shared
  environment references.
- `test_lists/envs/`: shared public runtime environments.
- `test_lists/source-export.json`: full source selection, per-family row
  digests, definition hashes and the combined Case/Suite equivalence manifest.

Generated CSV is a temporary execution artifact, not a maintained input. All
daily datasets use this generation path; the source-sanity CSV is independent
and remains unchanged.

## Generate locally

```bash
python3 -S .github/xtest/generate_cases.py \
  --definition .github/xtest/test_lists/op_perf_shm.json \
  --definition .github/xtest/test_lists/postsil_daily_shm.json \
  --suites .github/xtest/test_lists/suites.json \
  --env-root .github/xtest/test_lists/envs \
  --profile full \
  --source-revision 1111111111111111111111111111111111111111 \
  --runner-revision 2222222222222222222222222222222222222222 \
  --output /tmp/pccl-generated-cases
```

Use `--profile smoke` to generate two Cases, one from each family. Family
definitions also support their own more specific profiles and `--nodes` filter.
The output must not already exist.

The two-family example is a subset. The workflow's `full` selection
passes all maintained platform definitions to the same command.

## Workflow datasets

The workflow supports two `workflow_dispatch` choices:

- `smoke`: four Cases in one execution group, including one collective and one
  graph native unit Case.
- `full`: all 9,632 M890P Cases in 38 Suites before filtering. The scheduled
  1/2/4/8-node daily policy selects 9,623 Cases in 27 M890P groups and records
  the 9 sixteen-node Cases as excluded. Both platforms generate 16,636 Cases;
  the daily policy executes 16,627 Cases in 51 groups. Two-rack Suites are isolated from
  ordinary same-resource Suites and use `rack_policy: spread` with
  `rack_count: 2`. Ordinary M890P multi-node groups use `rack_policy: same`
  for automatic same-rack placement. OAM-810E multi-node groups use
  `segment_policy: same` instead, keeping all workers in one ICN segment.

The M890P full selection adds ten communicator Cases, one grouped symmetric
Case and three CopyEngine Broadcast Cases to the preserved source baseline.
Daily preparation also applies `platforms/oam810e_eic.json` to supported shared
families and adds 7,004 810E Cases, including its dedicated Device API Perf and
GIN P2P matrices. Combined dual-platform generation produces 16,636 Cases,
selects 16,627 in 50 daily groups, and retains each group's platform and
`node_selector`.
Dual-platform smoke has nine Cases in five groups,
including one 810E collective and one graph native unit Case.

Both platforms include two Shrink, three Grow, five Revoke and one grouped
symmetric graph replay Case in `full`. The standard build compiles and stages all four
binaries; the smoke and PR execution lists exclude these Cases.

The 810E allocation is derived from actual ranks per node rather than always
requesting 16 cards. MPI rank counts are divided by the number of nodes;
CommAbort multiplies its MPI processes by the thread and GPU counts; native
`num_gpus` and graph `num_threads * num_gpus` values determine their allocation.
Explicit device selections also reserve the span through the highest
local index, so graph `devices 0,3` requests four cards and
retains its topology instead of being compressed to two cards.
Every 810E allocation is then rounded up to the next power of two, so only 1,
2, 4, 8 or 16 cards are requested per node.
As a targeted exception, `gin_p2p_perf_810e_multi_nodes2_suite` reserves all 16
PPUs per node through `effective_cards_per_node`, while its command-derived
`cards_per_node=1` and `-np 2 -npernode 1` layout remain unchanged. This is
whole-node PPU isolation, not a guarantee of NIC exclusivity.
Grouping separates different rank counts before applying the 500-Case shard
limit. M890P keeps its 27 groups and allocation behavior.
At execution on both M890P and 810E, Case-local device indices are mapped to the
physical PPU list in
`NVIDIA_VISIBLE_DEVICES`, including explicit `HGGC_VISIBLE_DEVICES` and
`--devices` selections. Each worker validates its own allocation as a finite,
unique list of numeric indices before mapping; `all`, malformed entries and
duplicates (including equivalent values such as `9,09`) fail before launch.
The effective list is forwarded through MPI so parallel
Pods cannot silently fall back to the same host device 0/1. Out-of-range
selections fail before the benchmark starts. Quoted and unquoted numeric
selections retain their topology: `0,3` requires at least four allocated PPUs,
and a two-card override is rejected rather than changing the Case layout.
For daily debug runs, `groups.json` retains the command-derived
`cards_per_node` and records the scheduler request separately as
`effective_cards_per_node`. All three launch paths use this recorded request;
the result artifact retains it in `groups.json` and `daily-summary.json`.
This is the requested allocation, not a claim that pending Pods received devices.

The `rma_gin_p2p_perf` manual scope selects only the 83 RMA/GIN P2P
performance Cases. The `810e_gin_p2p_perf` scope selects only the 13 810E GIN
P2P performance Cases. The 810E GIN Suites preserve their source commands and
do not receive the Runner's common `NCCL_IB_ADAPTIVE_ROUTING=1` or
`NCCL_IB_OOO_RQ=1` defaults.

After the first for-test matrix row uploads its artifact, scheduled and manual
`build_artifactory` runs dispatch `full` with that exact GitHub Actions artifact
ID. Monday-Thursday scheduled builds allow 1/2/4/8 nodes; Friday's scheduled
build includes every daily Case and the 16-node group. Scheduled weekend
builds do not dispatch tests. Manual builds retain the 1/2/4-node dispatch
policy. Push-triggered builds still build and upload the for-test bundle but do
not automatically dispatch tests. The daily
dual-platform selection has 16,627 Cases in 51 groups with 9 exclusions.
Friday's weekly selection retains all 16,636 generated Cases without a
node-policy exclusion.
Manual dispatch uses the same
JSON generation path, requires `build_artifact_id` from a compatible build on
the same ref, defaults to 1/2/4/8 nodes, and can opt in to 16 nodes with
`allowed_nodes`. No legacy daily CSV dataset remains.

The per-group `cluster-run` queue-and-execution timeout is 1,440 minutes
(24 hours) for automatic runs and 2,880 minutes (48 hours) for Friday's weekly
run. Manual dispatch uses
`execution_timeout_minutes`, which defaults to 1,440 and can be set explicitly.
The execute Job allows 30 additional minutes for setup and cleanup. Suite and
Case timeouts are unchanged.

Both dispatch choices install HPN SDK 2.1.3 by default. Manual runs can use
`hpn_sdk_url` to select another trusted HTTPS package; dispatch inputs are not
secrets. Credentials, query parameters and fragments are rejected on the hosted
prepare runner before exporting the selected public URL to worker jobs. The
trusted URL is downloaded and installed once per worker before testing.
Installation failure is fatal and never falls back to the image package.
One run uses one URL.
Signed URLs are not supported by this public dispatch interface. Installer
validation also rejects query parameters and fragments without logging them.
The image and HPN selection are common to M890P and 810E; they are not platform
profile fields. Both platforms test the same for-test bundle, without rebuilding
the library or binaries. The report records the source revisions and bundle digest.

By default the executor forwards `NCCL_IB_ADAPTIVE_ROUTING=1` and
`NCCL_IB_OOO_RQ=1` through mpirun / `run_test.py` MPI options, even when
`NCCL_IB_DISABLE=1`. The 810E EIC Device API Perf and M890P CX8 CopyEngine
Broadcast cases preserve the internal suite transport options without injecting
those defaults.

Each generated bundle contains `generation.json` with definition and Suite
hashes, the selected profile, and the exact Case-key hash. The workflow copies
it into the Case-groups artifact. `export.json` retains the existing consumer
schema and records `xtest_version=not-used` explicitly. Source provenance is
retained separately from the public `pccl` revision.

## Performance Excel report

Prepare also writes `performance-cases.json` before resource-policy grouping.
The M890P full workflow selection contains 442 performance-related Cases, and
the dual-platform selection contains 585. The registry covers op_perf, rma_perf,
copyengine_perf, symetric_perf, device_api_perf and local_register_perf Suites.
Their source `OpDataCollector`, `CopyengineDataCollector` and
`SymetricDataCollector` implementations consume the same dual-layout table, so
the report intentionally shares `run_cases.parse_performance` for those output
formats. RMA alltoall/sendrecv Cases legally emit only nine-column out-of-place
rows. That single-layout exception is enabled only for
`rma_perf_shm_single_node_suite`; every other Suite retains the strict 13-column
parser. RMA completeness also parses explicit `--sizelist` curves, including
Gather/AllGather byte alignment and complete repeated curves; missing points are
`PARTIAL`. Report ranks preserve MPI `-np` precedence and otherwise derive
single-process benchmark ranks as `-t × -g`. Unregistered perf output formats
fail closed instead of being parsed with an incompatible table layout.

Ordinary `op_perf` Cases whose `check` remains `exit_code` and Cases later
excluded by the node policy remain in the selection. This preserves complete
report coverage rather than only the successfully executed subset.

After group reconciliation, the summary job uses `run_cases.parse_performance`
to read the retained `raw.log` files and generate
`PCCL_M890P_daily_perf_<run-id>.xlsx` and
`PCCL_810E_daily_perf_<run-id>.xlsx` for dual-platform runs. A manual platform
filter generates only that platform's workbook. Each workbook's overview,
execution totals, performance points, exclusions, Case coverage and metadata
are filtered to its platform; failed or unfinished Cases remain visible.
Evidence verification still inspects all groups before platform filtering, so
cross-platform duplicate or misplaced results cannot become valid by splitting
the workbooks.
Ordinary `exit_code` Cases contribute
performance data without gaining a performance gate. Execution failures,
missing results, unavailable tables, partial curves and missing log rows remain
visible as separate execution and data statuses.

GIN P2P native latency and throughput tables remain in `raw.log` and the
existing NAS results tree. They are not converted into the NCCL-style workbook,
whose columns assume dual-layout GB/s metrics.

Only `PASSED` Cases contribute valid performance points and detail rows.
Failed Cases remain visible in coverage, but their partial output is not counted
as valid performance evidence. Duplicate sizes, size zero and `N/A` validation
markers are preserved. Curve completeness follows the expected measurement
count per layout rather than a Case-plus-size uniqueness assumption.

The workbook contains an overview, per-topology tables, raw detail, Case
coverage and run metadata. It is uploaded as the independent
`pccl-daily-performance-report` artifact with 90-day retention, containing both
workbooks when both platforms are selected. Raw logs
remain in the run-owned NAS `results/` tree; the Excel report does not replace
that diagnostic evidence or the existing summary artifact.

XlsxWriter 3.2.5 is pinned with a SHA-256 digest in the existing dependency
artifact and imported directly from its wheel by the summary job; pip is not
required. Report generation is part of the final failure summary, so a missing
required report cannot pass silently.

## Validation boundary

The performance workbook's `Metadata` sheet records the selected image and
effective HPN SDK URL.

Tests compare every generated row with the source-export digests: all 9,618
source-selected M890P Cases and all 38 Suite definitions match,
including commands, checks, Suite resources, environment references and
explicit special Cases. The shared environment file contents are maintained
here and validated against their current digests, not against the source
revision. In particular, `device_api_single.env` uses `PCCL_DEBUG=WARN` to
avoid interleaving INFO logs with benchmark rows.

Two legacy `device_api` Plan/Suite identities are explicitly
normalized to the current source names; their 52 commands and resources remain
unchanged. The existing grouping and public input consumer accept the generated
bundle and reproduce the same 9,609 selected Cases, 27 groups and 9 resource
exclusions.

All current daily full Suites are covered, and no generated Python Case files
are produced. Hardware validation is limited to explicitly filtered datasets;
no unfiltered full hardware run has been started.

The 84 `p2pBandwidthLatencyTest` combinations remain outside the reviewed
PCCL daily scope. Three `use_ext_kernel` graph configurations are also skipped
because the public graph binary does not implement that option. Both exclusions
are recorded rather than generated.

Workflow run `43585016370` consumed source-exported families during prepare,
passed both single-node hardware Cases, retained source provenance in the
Case-groups artifact, and completed exact reconciliation and NAS cleanup.
