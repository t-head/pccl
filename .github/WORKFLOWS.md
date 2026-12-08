# GitHub workflows

CI and module review run independently. Pull requests targeting `main` must pass both
`PCCL Tests Gate` and `PCCL Review Gate`.

## CI checks and PPU tests

CI scans for secrets and checks commit messages and DCO sign-offs. After AI review passes
and a reviewer with repository write access approves the PR, CI builds PCCL and runs the
PPU tests. `PCCL Tests Gate` reports the results of the required jobs.

| File | Purpose |
| --- | --- |
| [source-sanity.yml](workflows/source-sanity.yml) | The sole PPU test pipeline and publisher of `PCCL Tests Gate`: PR prechecks and AI/human approval precede self-hosted builds, artifact-backed build distribution, one single-node job per profile, and one two-node job reusing the standard build. |
| [pccl-daily-full.yml](workflows/pccl-daily-full.yml) | Experimental dual-platform M890P/810E daily smoke/full execution with automatic same-environment groups, artifact-backed build and Case-group distribution, and exact per-group reconciliation. Full execution selects 1/2/4/8-node groups and is not a PR gate. |
| [workflows/scripts/](workflows/scripts/) | Build PCCL and the pinned public benchmark runner. |

The daily workflow generates its inputs from JSON test families. Its only dataset names are
`smoke` and `full`; the former `generated-smoke` and `generated-full` names do not exist.
`smoke` intentionally contains two single-node Cases. For multi-node debugging, select
`full` together with `nodes=2`, `nodes=4` or `nodes=8`, and optionally an exact Suite name.

`source-sanity.yml` runs on same-repository and fork pull requests, pushes to `main`, and manual dispatch. Every PR runs secret scanning, commit checks, AI review and human approval on GitHub-hosted runners first. Self-hosted builds and internal result processing start only after those gates succeed, so an unapproved fork PR receives no self-hosted allocation. The maintained Plan/Suite/Case definitions are the only test source. Their reviewed commands are exported to the versioned CSV files under `.github/xtest/minimal-csv`; GitHub does not install or import xtest/mmengine.

The final gate always runs on a GitHub-hosted runner without token permissions,
checkout, repository-script execution or NAS access. Internal result reconciliation
and cleanup are a separate `results` job; PRs must pass secret scanning, commit
checks, AI review, human approval and preparation before it can run. Approved
failed runs still clean up, while rejected PRs never execute internal result scripts.

Build jobs validate and publish the current Run's build archive to its run-attempt-scoped NAS cache before uploading the same files as a GitHub artifact backup. Test jobs probe that cache first and download the artifact only when the cache is missing or invalid. Successful runs remove transient build caches after testing and backup; failed or cancelled runs retain the formal cache for diagnostics, while retries in a new attempt restore from the GitHub artifact backup. Cache checks still enforce source revisions, build profile and archive SHA-256, while NAS permission or mount errors fail explicitly instead of being treated as cache misses.

### CSV Cases and commands

- `suites.csv` holds the composite Plan/Suite key, node and card resources, outer timeout and shared environment filename.
- `standard.csv` and `notsm.csv` hold one Case per row with `(plan, suite, name, check, cmd)`.
- `export.json` records the format, source and public-runner revisions and the exporting xtest version.
- `run_cases.py` executes the captured command through `/bin/sh -c` without reconstructing Runner arguments. Only documented literal runtime bindings are expanded.

Preparation and result reconciliation validate the full exports against the
scheduled resource layout: standard on one or two nodes and notsm on one node,
with `VALIDATION_CARDS` cards per node. Unsupported node or card requests fail
before execution rather than disappearing from the selected coverage.

Validate selections without running hardware:

```bash
python3 -S -B .github/xtest/run_cases.py   --input .github/xtest/minimal-csv --profile standard --nodes 1 --validate-only
python3 -S -B .github/xtest/run_cases.py   --input .github/xtest/minimal-csv --profile notsm --nodes 1 --validate-only
```

Result checks are `exit_code`, `validation_summary` and `performance`. Performance requires command success, a validation summary and a valid table, and emits `metrics.csv`; there is no baseline or sample-stability gate. Raw logs remain unmodified in the private results area.

### Build artifacts and NAS cache

standard and notsm are each built once and must be uploaded as GitHub Actions artifacts with source revisions, profile and archive SHA-256. A per-profile staging job reuses a valid run-attempt-scoped NAS cache or downloads the artifact once and validates it before publication. The standard single-node and two-node jobs therefore share one artifact download, while each single-node job extracts into its own local workspace.

The two-node master extracts to a NAS directory visible to both workers and removes that directory through an EXIT trap. After result reconciliation, the final cleanup removes only this run attempt's `staging/`, `cache/` and `shared-standard/` directories. Results and raw logs are preserved. Cache hits and cleanup never rely on file existence alone: source revisions, profile, SHA-256 and run-attempt-scoped paths are verified. Build artifacts have an explicit retention period to control multi-GB storage use.

Retry publication takes a per-cache interprocess lock outside the directory being
replaced, with a five-minute wait limit. The NAS must honor shared advisory locks.
The cache root, profile parent and cache directories are searchable, and artifact
files are readable by different worker identities before publication (`0755`
directories, `0644` files), including the retry path. The writable run root and
results permissions are not narrowed by this repair.

## From review assignment to merge

When a non-draft PR is first opened targeting `main` or `release/*`, PCCL automatically
classifies it once. Drafts are skipped until they become ready for review; that event
classifies the PR only if no classification has been saved. Later pushes, reopening,
target changes, repeated draft-to-ready transitions and automatic workflow retries reuse
the saved classification rather than running the classifier again.
The bot's **Review modules** comment lists the primary module, a secondary module if present,
other affected modules, and a link to [Module members](skills/pccl-review-assignment/modules.json).
It mentions the assigned invitees as `@login, please review as **Reviewer**` or
`**Maintainer**` for their module, omitting author exemptions and manually cancelled invitations.
PCCL invites the primary module's Maintainer unless they are the PR author, and a rotating
non-author Reviewer for each primary or secondary module. Reviewer authors are not exempt;
the rotation skips the author and selects another candidate. If the author is the only
Reviewer candidate, that invitation slot remains empty without counting as an exemption.
If the remaining invitations do not meet the gate's minimum coverage, manually invite
another listed non-author. Automatic invitations work for forks too; external authors do
not need permission to invite people in the upstream repository.

### If the assignment needs adjusting

Use GitHub's **Reviewers** sidebar to request or remove a person's review. Only directly
invited people listed as the Lead, a Maintainer or a Reviewer in
[Module members](skills/pccl-review-assignment/modules.json) become required.
People outside that list can review, but their invitations and approvals do not affect
this gate. To make an unlisted reviewer required, add them to the module member list first.
Removing an invitation cancels that person's requirement. When replacing someone, remove
the original invitation as well as inviting the replacement; another same-module approval
does not automatically substitute. GitHub controls who can manage invitations, including
repository writers and organization members with triage access. Team requests and bots
are not individual approval requirements; invite the people whose approvals you need.

Submitting a review does not remove the requirement, even when GitHub no longer lists
a pending request. The invitation history retains it until an explicit removal.
If GitHub only offers **Re-request review** for someone who has already reviewed,
request again before removing that request. Confirm the cancellation in Gate **Details**;
cancelling an invitation does not dismiss an existing **Request changes** review or
bypass GitHub's own merge rules.

Manual invitations and cancellations carry forward across pushes and routing retries.
The bot does not restore a manually cancelled invitation; request that person again
in GitHub to restore the requirement. After reclassification, the bot withdraws obsolete
pending automatic requests, without withdrawing manually managed invitations. It does
not re-request obsolete automatic invitees just to withdraw them. Until explicitly
cancelled, their approval remains required; use the cancellation steps above when it
is no longer needed.
After a push, the bot re-requests current default or manually invited members who have
reviewed only older commits and have no pending request. It does not repeat pending
requests or re-request someone who has already reviewed the current HEAD.
These reminders leave manually managed invitations under manual control.

### What turns the review gate green?

At least one non-author module member must remain invited, and every required reviewer
must have a valid **Approve** for the current HEAD.
Comments are not approvals, and dismissed, changes-requested or old-commit verdicts do
not satisfy the gate. Gate **Details** identifies the people whose approvals are missing.
The required set, including author exemptions, must include two different people:

- A Maintainer for any module, not necessarily the primary module.
- At least one other person from [Module members](skills/pccl-review-assignment/modules.json),
  from any module and in any listed role.

Only an author who is a Maintainer of a classified affected module can satisfy one of
these places without an invitation or approval vote. Reviewer membership never creates
an author exemption, even when the author is a module's sole Reviewer. Maintainer membership
in an unrelated module does not qualify either. One person holding multiple roles still
counts as one person, and exemptions do not waive anyone else's invitation.
Without a Maintainer author exemption, two distinct listed non-authors must approve,
including at least one Maintainer. With that exemption, at least one invited non-author
must still approve. Manual replacement invitees need not belong to the classified modules,
so a classification mistake does not force approval from the primary module's Maintainer.
All required reviewers must approve, not just the minimum pair.

These requirements also apply to the Lead and to Lead-authored PRs; ordinary module
roles and author exemptions still count. Exceptional merges use GitHub's explicit
**Bypass rules and merge** action, if the merging user has the required bypass permission.
Being listed as Lead does not grant that permission, and bypassing a rule does not turn
this gate green.

After an invitation change, push or review change, allow the gate to refresh. If an
invitation update was interrupted, its **Details** link identifies the run to retry.
For a merge to `main`, check both `PCCL Review Gate` and `PCCL Tests Gate`, along with
GitHub's other required checks. CI and hardware tests remain independent of review approval.

### Preparing the squash message

For a multi-commit PR targeting `main`, a successful review gate lets the preview
job automatically generate a **Suggested squash commit body**. Match the commit printed
in the comment to the HEAD you plan to merge. Check its summary, issue references and
sign-offs, then paste the body into **Squash and merge** and review the title.
PR updates trigger cleanup without waiting for the review gate or generating a new body.
Cleanup reads the latest PR state and removes previews for older commits, or all previews
when the PR is closed, draft, single-commit or no longer targets `main`. Editing only the title
or description preserves the current-commit preview while the PR remains eligible.
Cleanup and generation share a per-PR queue; allow the workflow to finish and still check
the printed commit before copying.
On automatic refreshes, only a current-commit preview stays visible while the gate is pending.
A failed or cancelled gate run cannot generate a preview from an earlier green status,
and a red gate removes the remaining preview.

To generate a preview without waiting for the review gate, open **Actions → PCCL Commit
Message Preview → Run workflow**, select `main` and enter the PR number in `pr_number`.
GitHub controls who can run the workflow. Manual generation requires an open, non-draft,
multi-commit PR targeting `main`, but does not check the review gate. It neither approves
the PR nor changes merge permissions; later automatic refreshes still apply the cleanup
rules above.

Both generation paths check source commit messages and the generated body for known AI tool
signatures before publication. The generated body must also preserve every source
`Signed-off-by` and `Co-authored-by` trailer in first-occurrence order, removing exact
duplicates. Missing, changed or added trailers reject publication. A rejection keeps any
current-commit preview and asks for correction; it does not silently remove or invent
human co-authors or DCO sign-offs. Successful publication replaces any current-commit
preview only after the new comment is posted.

### Maintaining the workflow

[Routing](workflows/review-routing.yml) classifies the patch on a non-draft `opened` or
`ready_for_review` event only when no classification is saved, or on a deliberate manual run,
then passes the result to the [invitation workflow](workflows/review-module.yml).
Automatic retries with a saved classification skip both CLI installation and classification,
and refresh invitations from that record. Later pushes, reopening and target changes
also reuse the saved record without classifying or advancing rotation.
Completion refreshes the [gate](workflows/review-gate.yml), including
bot requests that do not trigger another Actions run. Native [invitation events](workflows/review-command.yml) and
[review events](workflows/review-event.yml) also refresh the gate without rerunning
classification or sending invitations. Gate completion triggers the
[squash preview](workflows/review-squash-preview.yml). PR pushes, edits, draft conversions
and closures also trigger that workflow directly for cleanup only, without generating a body.

GitHub's invitation timeline is the durable record of required people and explicit
cancellations, not the pending-request list. The state branch stores classification,
default rotation choices and the run ID of any unfinished invitation update. That marker
is saved before invitations and cleared after synchronization and notification succeed.
It blocks the gate across pushes; Gate Details links to the routing run to retry.
The [classification prompt](skills/pccl-review-assignment/SKILL.md) selects at most two modules
in priority order, without a line-count threshold. Keep each module's Maintainer separate
from its Reviewer list.

The gate checks that the saved classification belongs to this PR, and reuses it across
HEAD and target-branch changes. Approvals still have to match the current HEAD.
Gate Details distinguishes the classified commit from the current HEAD; the saved reason
and patch-completeness notices describe that classified commit, not later changes.
Title-only and description-only edits do not refresh invitations or classify again.

Before saving a new classification, routing rechecks the complete file list, available
patches, PR identity, HEAD, target branch and classification policy. Title and description
edits or an advancing target tip with an unchanged diff do not discard an in-flight
classification. Retrying an invitation job with the same already-saved classification
reuses its choices without rechecking the original diff, even after HEAD advances.
An incomplete individual patch is omitted with a manual-review notice; an incomplete
file list still stops new classifications. During invitation updates, HEAD, base SHA,
target and PR lifecycle changes still stop the update rather than applying an outdated plan.

To create a missing classification or deliberately refresh it for an open, ready PR
targeting `main` or `release/*`, run
`gh workflow run review-routing.yml --ref main -f pr_number=NUMBER`.
Use this after a failed initial classification or when later changes warrant new module
coverage. Draft PRs normally receive their first classification automatically when marked
ready. Otherwise, adjust the invited people in GitHub; pushes and retargeting alone do not
require a new classification.
After successfully publishing the concise module summary, routing removes its old
per-person assignment notices.
Wait for routing to succeed, check the invited people and wait for the new gate verdict
before merging.
