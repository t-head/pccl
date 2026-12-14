# GitHub workflows

CI and module review run independently. Pull requests targeting `main` must pass both
`PCCL Tests Gate` and `PCCL Review Gate`.

- [CI checks and PPU tests](docs/ci.md) — maintained by the `ci` module: test coverage,
  PR checkin (`PCCL Tests Gate`), daily runs, and CI maintenance.
- [Review and merge workflows](docs/review.md) — maintained by the `workflow` module:
  reviewer assignment, approval rules (`PCCL Review Gate`), squash previews, and workflow maintenance.

To validate only 810E EIC Device API Perf, dispatch `build_artifactory` with
`test_scope=810e_eic_device_api`, `os_versions=["ubuntu2404"]`, and
`hggcrt_versions=["13"]`. It builds the for-test bundle and dispatches the
one- and two-node suites on `oam810e_eic`; the default `all` scope is unchanged.
