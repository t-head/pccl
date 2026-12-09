# GitHub workflows

CI and module review run independently. Pull requests targeting `main` must pass both
`PCCL Tests Gate` and `PCCL Review Gate`.

- [CI checks and PPU tests](docs/ci.md) — maintained by the `ci` module: test coverage,
  PR checkin (`PCCL Tests Gate`), daily runs, and CI maintenance.
- [Review and merge workflows](docs/review.md) — maintained by the `workflow` module:
  reviewer assignment, approval rules (`PCCL Review Gate`), squash previews, and workflow maintenance.
