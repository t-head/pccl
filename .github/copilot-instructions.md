# PCCL code review instructions

## Review scope

Review the full PR on the first pass. For follow-up reviews, check the net
change from Copilot's last completed review to the current PR head.

- Use the commit of the latest submitted Copilot review on this PR,
  including a review with no inline comments. Compare it directly with
  the current head across all intervening commits, even after a force-push.
- The PR description can link that review and include a short
  `git diff -U0 <reviewed-sha> <head-sha>` excerpt. Check both revisions
  and the actual edits before using it. Ignore stale context. If the
  reviewed snapshot is unavailable, require independent evidence that
  the update caused the problem. The full PR diff alone is insufficient.
- Start with the edits in this update. Treat all other lines as context,
  even if GitHub marks them as additions. Only comment inline on causal
  edits also present in the current PR diff. If the snapshots are identical
  or no edits overlap, leave no new inline comments. Check removals for
  regressions without reopening unrelated edits in the remaining files.
- Check the same input in both versions. Skip problems with unchanged
  impact, even if you missed them earlier or the line was rewritten.
  Match existing threads by cause and impact, including outdated and
  resolved threads. Check whether each problem still exists at the
  current head. Report a regression when a fix is undone.
- For each new finding, explain how the edit introduced, exposed or
  materially worsened the problem, including effects in unchanged files.
  Apply these checks to tests and documentation too.

## Review criteria

Review correctness and compatibility risks in the changed code through four questions:

- Can communication complete with correct results?
- Is concurrent and asynchronous execution safe, including synchronization and resource lifetimes?
- Are failures reported and propagated so affected work can stop or recover safely?
- Will existing applications and plugins remain compatible?

Apply only checks relevant to this change. Start with applicable entries in the
"AI Review Mandatory Rejections" category, then other relevant categories.
For each finding, explain the triggering conditions, affected code path, and
resulting impact. Keep optional style advice distinct from correctness findings;
do not turn recommendations into mandatory requirements.

When reviewing a pull request, read and apply the relevant checks in
[the shared review rules](../.agents/review_rules.yaml), and follow
[the contribution guidelines](../CONTRIBUTING.md).

The shared review rules are maintained in YAML for use by local skills and other
review platforms. The priorities above summarize that checklist; keep detailed
requirements in the shared file rather than duplicating them here.

If the referenced files cannot be read, report that limitation instead of claiming
their checks were applied. Base findings on the changed code and available
evidence; do not claim a build or test ran without evidence.
