---
name: pccl-contribution
description: Prepare PCCL issues, commits, and PRs, handle review feedback, and perform authorized updates or merges. Use for contribution work, not general Git questions or unrelated coding.
---

# PCCL Contribution Workflow

Use the section needed for the current task. Follow the requirements and recommendations in [CONTRIBUTING.md](../../../CONTRIBUTING.md) without adding stricter rules.

## Authorization

- Prepare and validate requested changes before seeking missing approval. Present the diff, rationale, and results.
- Issue creation/edits, commit/amend, push, PR edits, replies, and thread resolution need authorization for the changes and operations. Reuse existing approval within that scope.
- Review comments do not authorize changes. New fixes or scope changes need approval unless existing authorization covers them.

## Issue and PR Assignment

Assign new issues and PRs to their authors when you have permission.
Use a different assignee only when explicitly instructed.
If you lack permission, leave the item unassigned and report that a maintainer needs to assign it.

## Issue

Choose the template by the issue's purpose; do not default to `Task`.

| Template | When to use | Issue type |
|---|---|---|
| `BUG.yaml` | Incorrect behavior, failures, or performance regressions | `Bug` |
| `FEATURE.yaml` | A new capability or improvement | `Feature` |
| `TASK.yaml` | Scoped implementation work, testing, documentation, refactoring, or maintenance | `Task` |
| `QUESTION.yaml` | Usage, configuration, or interface questions | `Task` |

1. Read the matching template under `.github/ISSUE_TEMPLATE/`, use its field labels as body headings, and follow its prompts and required fields. Keep optional fields optional; ask for missing required information instead of inventing it.
2. When using CLI/API tools, format the body from the template, preserve its top-level `title` prefix, and explicitly set the issue type to its top-level `type` value. Copying the body alone does not apply template metadata.
3. After authorized creation, read back the title, body, type, and assignee from GitHub. Verify the template prefix, required fields, selected type, and author assignment. Correct omissions within the authorized scope; if permissions prevent a correction, report the limitation instead of claiming completion.

Check `gh issue create --help` for `--type` support. The example below uses the Task template:

```bash
gh issue create --repo t-head/pccl --title "[Task]: <summary>" --body-file issue.md --type Task
```

If the CLI does not support `--type`, set the type through the GitHub API or UI after creation.

## Commit

1. Create a working branch from the confirmed target branch, or reuse this task's existing branch. Refer to the [branch naming recommendations](../../../CONTRIBUTING.md#getting-started) when naming a new branch.
2. Review the full diff, including staged changes. Stage only approved files or hunks; exclude unrelated changes and private notes.
3. Follow [Commit Messages](../../../CONTRIBUTING.md#commit-messages) for format and issue references. Ask for missing issue context; do not invent or create issues without authorization.
4. Verify the author and matching DCO identity. Preserve authorized sign-offs, co-author trailers, compatibility information, and issue intent.
5. Validate before committing. After creating or amending, check that the diff and message describe the complete change.

When changing only the message, keep committed content unchanged. Do not rewrite existing commits solely for capitalization or spacing. For multi-commit PRs targeting `main`, a green `PCCL Review Gate` posts a **Suggested squash commit body** preserving source `Signed-off-by` and `Co-authored-by` trailers in order and rejecting AI tool attributions (see [review.md](../../../.github/docs/review.md#squash-commit-message-preview)).

## Push and PR

1. Confirm the repository, working branch, and target; fetch the actual target.
2. Preserve commit contents, authorship, and sign-offs. Review the full target-to-head diff.
3. If HEAD lacks the latest target tip, automatically rebase before pushing. Require a clean worktree and verified target; abort and report conflicts.
4. Verify the remote branch tip. For rewrites, use `--force-with-lease=<ref>:<expected-sha>`; stop on unexpected changes. Never push directly to protected targets.
5. Use the PR template and English text covering the final change, actual validation, limitations, and a relevant open issue. For existing PRs, compare the title and description with the full `target...HEAD` diff and propose updates when behavior, design or validation changes. Check that documentation links describe the stated version. Apply authorized edits and read them back.
6. Prefer opening a PR as a draft (`gh pr create --draft`)—or converting an existing PR back to draft—when the change is still in progress, seeking early feedback, blocked on another PR or decision, paused, or undergoing substantial rework.
7. Check CI and reviews for the current HEAD, including automated AI reviews (such as GitHub Copilot). Report pending or failed checks and any unresolved high-risk or high-severity AI findings separately; an AI gate passing does not prove a completed review.

## Review Comments and Feedback

- Write all PR review comments and thread replies in polite, constructive, and specific English on the relevant diff line or discussion thread, explaining the behavior or rationale clearly.
- Evaluate each incoming comment against the code, rules, and discussion: actionable, inapplicable/incorrect, or needing evidence. Fix and validate actionable findings within the authorized scope.
- Always reply before resolving a review thread: confirm the fix (citing the update or commit) when addressed, or explain the reason and evidence when not fixing it. Resolve fixed threads only after publishing and verifying the fix, and get a human decision before resolving unadopted human review comments.
- Treat automated AI review comments separately from human reviews: address all unresolved high-risk or high-severity (including critical) findings on the current HEAD before merging. Check both the review overview and linked inline threads (Copilot records severity badges in the review overview rather than in each inline comment body). Fix and validate valid defects within the authorized scope; for false positives or intentional trade-offs, reply with concrete code evidence and obtain a human reviewer or maintainer decision before resolving. Low-severity AI suggestions do not require human sign-off to leave unadopted.

## Merge

1. Verify that the PR title and description reflect the final diff and validation results, and that documentation links support their claims. Present the final repository/PR, target, HEAD SHA, method, title/message, CI and approvals, unresolved discussions (highlighting any unresolved high-risk/high-severity AI review findings), and validation limits. For squash, check any current-HEAD **Suggested squash commit body** comment, verify final authorship/sign-offs, and preserve authorized trailers and issue intent.
2. Obtain explicit human approval for this merge. Push permission, passing CI, or a request to finish the PR is insufficient. Reuse approval only while HEAD, target, method, and message remain unchanged.
3. Recheck immediately before merging; unmet checks or approvals block it. Do not bypass protection or enable auto-merge without explicit authorization.
4. Guard the expected HEAD when supported. Verify and report the resulting commit and merge method.

## References

- [CONTRIBUTING.md](../../../CONTRIBUTING.md): contribution, commit message, issue, and DCO policy.
- [Review rules](../../review_rules.yaml): code-review checklist.
- [PR template](../../../.github/pull_request_template.md): PR description structure.
- [Issue templates](../../../.github/ISSUE_TEMPLATE/): Bug, Feature, Question, and Task forms.
- [CI checks and PPU tests](../../../.github/docs/ci.md): test coverage, PR checks, and CI maintenance.
- [Review and merge workflows](../../../.github/docs/review.md): reviewer assignment, `PCCL Review Gate`, and squash previews.
- [README.md](../../../README.md): build and validation.
