# Review and merge workflows

Maintained by the `workflow` module. See the [workflow overview](../WORKFLOWS.md) for required PR gates.

## For maintainers and reviewers

### Reviewer assignment and adjustments

- **Automatic assignment**: when a PR targeting `main` or `release/*` first becomes ready for review, PCCL classifies it once, invites the primary Maintainer plus a rotating Reviewer per primary/secondary module (skipping the author), and posts a **Review modules** summary linking [Module members](../skills/pccl-review-assignment/modules.json). Later pushes and edits reuse this classification.
- **Manual add or remove**: manage invitees in GitHub's **Reviewers** sidebar. Manual changes persist across pushes, and new pushes re-request invitees who reviewed older commits without a retained **Approve** (re-request a Maintainer manually when ready to verify a follow-up commit).

### Review gate (`PCCL Review Gate`)

- **Approvals**: all invited [Module members](../skills/pccl-review-assignment/modules.json) must **Approve**; uninvited non-author members also count, unlisted accounts/teams/bots are ignored, and any active `CHANGES_REQUESTED` from a listed member blocks.
- **Minimum coverage**: at least **2 distinct listed members**, including a Maintainer or the Lead Maintainer.
- **Author Maintainer credit**: a Maintainer author of an affected module fills one slot (noted in **Review modules**); at least one non-author must still approve.
- **Follow-up pushes**: prior **Approve** verdicts carry over unless manually dismissed or replaced by `CHANGES_REQUESTED`. Current HEAD still needs an active **Approve** on that SHA from a non-author Maintainer (or any non-author member with author Maintainer credit).
- **High-risk AI review findings**: if the latest automated AI review overview (such as GitHub Copilot) reports High or Critical findings whose conversation threads are still unresolved, the gate stays pending until those findings are fixed or their threads are resolved after human review (then refreshed by a new review, push, or manual workflow dispatch). If the AI review check itself encounters an API error, it fails open with a warning so human approval gating is not disrupted.

### Squash commit message preview

- **Auto preview**: for multi-commit PRs targeting `main`, a green `PCCL Review Gate` posts a **Suggested squash commit body** and cleans up stale previews automatically. Verify the printed commit SHA matches HEAD and review the summary, issue references, sign-offs, and merge title before pasting into **Squash and merge**.
- **Manual preview**: run **Actions → PCCL Commit Message Preview → Run workflow** on `main` with `pr_number` for an open, non-draft, multi-commit PR targeting `main` (does not approve or change merge rules).
- **Validation**: rejects known AI tool attributions and preserves all source `Signed-off-by` and `Co-authored-by` trailers in first-occurrence order.

## Maintaining the workflow

### Workflow pipeline

| File | Responsibility |
| --- | --- |
| [review-routing.yml](../workflows/review-routing.yml) | Classifies a PR once on first ready (or manual dispatch) via [pccl-review-assignment](../skills/pccl-review-assignment/SKILL.md) (up to 2 modules for automatic invitations, plus `additional_modules` for other affected modules) and triggers invitation sync. |
| [review-module.yml](../workflows/review-module.yml) | Syncs reviewer invitations and updates the **Review modules** comment. |
| [review-gate.yml](../workflows/review-gate.yml) | Computes and publishes `PCCL Review Gate`. |
| [review-command.yml](../workflows/review-command.yml) / [review-event.yml](../workflows/review-event.yml) | Refresh the gate on GitHub invitation or review events without reclassifying. |
| [review-squash-preview.yml](../workflows/review-squash-preview.yml) | Generates squash previews when the gate turns green and cleans up stale previews. |

### State and operations

- **Source of truth**: GitHub's invitation timeline records required people and cancellations; the state branch stores only saved classification, rotation choices, and any unfinished invitation-update run ID (retry via Gate **Details**).
- **Roster rule**: keep each module's Maintainer separate from its Reviewer list in [modules.json](../skills/pccl-review-assignment/modules.json).
- **Manual classification / refresh** (open, ready PR targeting `main` or `release/*`):

```bash
gh workflow run review-routing.yml --ref main -f pr_number=NUMBER
```
