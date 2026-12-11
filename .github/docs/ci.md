# CI checks and PPU tests

Maintained by the `ci` module. See the [workflow overview](../WORKFLOWS.md) for required PR gates.

## For contributors and reviewers

### Test coverage overview

CI runs on two hardware platforms:
- **M890P** (`ZW-M890P + CX8`): 8 cards/node, same-rack placement for ordinary multi-node runs.
- **OAM-810E** (`OAM-810E + EIC`): power-of-two card allocation per job, same-segment placement for daily multi-node runs (no rack constraint).

| Scenario | Role | M890P | OAM-810E | Case definitions |
| --- | --- | --- | --- | --- |
| **PR checkin** ([source-sanity.yml](../workflows/source-sanity.yml)) | Required PR gate | 1-node (`standard`, `notsm`) & 2-node (`standard`) | 1-node (`standard`, `notsm`) & 2-node (`standard`) | [MINIMAL_CSV.md](../xtest/MINIMAL_CSV.md) |
| **Manual `smoke`** ([pccl-daily-full.yml](../workflows/pccl-daily-full.yml)) | Manual sanity (default) | 1-node | 1-node & 2-node | [ON_DEMAND_TEST_LISTS.md](../xtest/ON_DEMAND_TEST_LISTS.md) |
| **Daily / manual `full`** ([pccl-daily-full.yml](../workflows/pccl-daily-full.yml)) | Auto nightly & manual | Monday-Thursday: 1/2/4-node; Friday weekly: every daily Case plus 8/16-node; manual: up to 8/16-node | 1/2-node | [ON_DEMAND_TEST_LISTS.md](../xtest/ON_DEMAND_TEST_LISTS.md) |

### PR checkin (`PCCL Tests Gate`)

- **Prechecks before hardware**: every PR targeting `main` or `release/**` runs secret scanning, commit/DCO checks, AI review, and write-access human approval on GitHub-hosted runners first. Hardware builds and PPU tests start only after those checks pass.
- **Gate verdict**: `PCCL Tests Gate` aggregates all required build, single-node, two-node, and result-reconciliation jobs across both platforms.

## Maintaining CI workflows

Before installing the HPN SDK, each Ubuntu PR checkin or daily worker tries
Tsinghua, then USTC, then Aliyun, requiring a complete APT index refresh. The first
successful mirror becomes the only active Ubuntu source for that container:
the HPN SDK installer and subsequent APT commands use it. If all three fail,
worker setup fails before installing the SDK. The host APT configuration is not changed.

### Workflow pipeline

| File | Responsibility |
| --- | --- |
| [source-sanity.yml](../workflows/source-sanity.yml) | Runs PR prechecks, dual-platform PPU sanity tests, result reconciliation, and `PCCL Tests Gate` (triggers on PRs targeting `main` or `release/**`, `main` pushes, and manual dispatch). |
| [build-artifactory-ppu.yml](../workflows/build-artifactory-ppu.yml) | Builds PCCL distribution tarballs and `pccl-tests` binaries across supported OS / HGGCRT images, transfers artifacts, and dispatches daily runs. |
| [pccl-daily-full.yml](../workflows/pccl-daily-full.yml) | Generates and executes dual-platform `smoke` and `full` test groups with per-group reconciliation and performance workbooks. |

### Test inputs and local validation

- **PR checkin CSVs**: exported under `.github/xtest/minimal-csv` (M890P) and `.github/xtest/minimal-csv-oam810e-eic` (OAM-810E), executed by `.github/xtest/run_cases.py` without `xtest`/`mmengine`. Validate selections locally without hardware:

```bash
python3 -S -B .github/xtest/run_cases.py --input .github/xtest/minimal-csv --profile standard --nodes 1 --validate-only
python3 -S -B .github/xtest/run_cases.py --input .github/xtest/minimal-csv --profile notsm --nodes 1 --validate-only
python3 -S -B .github/xtest/run_cases.py --input .github/xtest/minimal-csv-oam810e-eic --profile standard --nodes 1 --validate-only
```

- **Daily / manual dispatches**: generated from `.github/xtest/test_lists` ([ON_DEMAND_TEST_LISTS.md](../xtest/ON_DEMAND_TEST_LISTS.md)). The for-test bundle is the first build matrix row. Nightly `build-artifactory-ppu.yml` runs dispatch `full` after Monday-Thursday builds (`allowed_nodes=1,2,4`) and the complete weekly plan after Friday builds, including every daily Case plus 8/16 nodes. Push-triggered builds still build and upload the bundle but do not automatically dispatch tests. Manual dispatches default to `smoke` (with `allowed_nodes=1,2,4,8`), require an unexpired `build_artifact_id` from the same ref (artifact ID, not build run ID), and can filter by `platform`, `nodes`, `allowed_nodes`, or `suite`.

### Security isolation, cache, and logs

- **Isolation**: unapproved fork PRs receive no self-hosted allocation and never execute internal result scripts. The final `PCCL Tests Gate` job runs on a GitHub-hosted runner without token permissions, checkout, repo scripts, or NAS access.
- **Cache & cleanup**: each profile builds once and uploads an Actions artifact; test jobs prefer a verified run-attempt-scoped NAS cache and fall back to the artifact on cache miss (NAS mount/permission errors fail explicitly). Successful runs clean transient attempt caches while keeping results; failed or cancelled runs retain the cache for diagnostics while retries in a new attempt restore from the artifact backup.
- **Checks & logs**: checks are `exit_code`, `validation_summary`, and `performance` (emits `metrics.csv`, no baseline gate). Raw logs stay in the private results area, and diagnostic logs (including raw logs and host `dmesg`) are uploaded in the run's results artifact.
