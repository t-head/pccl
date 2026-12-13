"""Refresh module Reviewer and Maintainer approvals after routing or review changes."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import review_automation as routing
import reviewer_api
import reviewer_state

CHECK = "PCCL Review Gate"
FULL_PASS_DESCRIPTION = "All required reviewers approved the current commit; approval requirements met"
RETAINED_PASS_DESCRIPTION = "Prior approvals retained; current commit verified"
AWAITING_HEAD_MAINTAINER_DESCRIPTION = "Awaiting Maintainer approval on current commit"
AWAITING_HEAD_MEMBER_DESCRIPTION = "Awaiting current-commit approval from a module member"
REVIEW_TRIGGER = ".github/workflows/review-event.yml"
SOURCES = {".github/workflows/review-routing.yml": {"pull_request_target", "workflow_dispatch"},
           ".github/workflows/review-command.yml": {"pull_request_target"},
           REVIEW_TRIGGER: {"pull_request_review"}}


def event_pr_number(run, repository, sources=SOURCES):
    if (run["repository"]["full_name"] != repository or
            run["event"] not in sources.get(run["path"].split("@", 1)[0], set())):
        raise ValueError("Unexpected review workflow")
    match = re.fullmatch(r"PCCL review for PR #(.+)", run["display_title"], re.DOTALL)
    if not match:
        raise ValueError("Review workflow did not identify a PR")
    number = int(match[1])
    if number <= 0:
        raise ValueError("Invalid PR number")
    if run["pull_requests"] and not any(item["number"] == number for item in run["pull_requests"]):
        raise ValueError("Review workflow title conflicts with GitHub's PR association")
    return number  # Fork notifications can omit the PR list. Always read verdicts from the PR API.


def publish_status(api, sha, state, description):
    api.request("POST", f"/statuses/{sha}", {
        "context": CHECK, "state": state, "description": description,
        "target_url": f"https://github.com/{api.repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"})


def verify_review_trigger(api, sha):
    """A green gate relies on the PR workflow forwarding later review dismissals."""
    trusted_blob = subprocess.check_output(["git", "rev-parse", f"HEAD:{REVIEW_TRIGGER}"],
                                           cwd=routing.ROOT, text=True).strip()
    workflows = api.request("GET", f"/contents/.github/workflows?ref={sha}")
    if not any(file["path"] == REVIEW_TRIGGER and file["type"] == "file" and file["sha"] == trusted_blob
               for file in workflows):
        raise ValueError("The PR must include the deployed review notification workflow to refresh approvals")


def saved_review_state(api, number):
    return reviewer_state.read_pr_assignments(api, number)


def pr_classification(pr, record):
    classification = record["classification"]
    if classification and classification.get("pr_number") == pr["number"]:
        return classification
    return None


def stale_dismissed_approvals(history):
    """Return review IDs of approvals automatically dismissed by a push."""
    stale = set()
    for event in history:
        if event.get("event") != "review_dismissed":
            continue
        dismissed = event.get("dismissed_review") or {}
        review_id = dismissed.get("review_id")
        commit_id = dismissed.get("dismissal_commit_id")
        if (type(review_id) is int and review_id > 0 and
                str(dismissed.get("state") or "").lower() == "approved" and
                isinstance(commit_id, str) and re.fullmatch(r"[0-9a-f]{40}", commit_id)):
            stale.add(review_id)
    return stale


def retained_and_head_approvals(pr, reviews, history, members):
    """Return (retained_approvals, head_approvals, blocking_changes, prior_shas)."""
    head_sha = pr["head"]["sha"]
    stale_approved_ids = stale_dismissed_approvals(history)
    verdicts = {user_id: review for user_id, review in routing.latest_review_verdicts(pr, reviews).items()
                if user_id in members}
    blocking_changes = {user_id for user_id, review in verdicts.items()
                        if review["state"] == "CHANGES_REQUESTED"}
    retained, head = set(), set()
    prior_commits = {}
    for user_id, review in verdicts.items():
        state = review["state"]
        if state != "APPROVED" and not (state == "DISMISSED" and review["id"] in stale_approved_ids):
            continue
        retained.add(user_id)
        commit_id = review.get("commit_id")
        if commit_id == head_sha and state == "APPROVED":
            head.add(user_id)
        elif commit_id != head_sha and isinstance(commit_id, str) and re.fullmatch(r"[0-9a-f]{40}", commit_id):
            key = (review.get("submitted_at") or "", review["id"])
            if commit_id not in prior_commits or key < prior_commits[commit_id]:
                prior_commits[commit_id] = key
    prior_shas = [sha for sha, _ in sorted(prior_commits.items(), key=lambda item: item[1])]
    return retained, head, blocking_changes, prior_shas


def format_compare_note(repository, prior_shas, head_sha):
    if not prior_shas:
        return ""
    head_short = head_sha[:12]
    if len(prior_shas) == 1:
        return f" ([compare changes](https://github.com/{repository}/compare/{prior_shas[0][:12]}..{head_short}))"
    links = [f"[{sha[:12]}..{head_short}](https://github.com/{repository}/compare/{sha[:12]}..{head_short})"
             for sha in prior_shas]
    return " (compare changes: " + ", ".join(links) + ")"


def has_maintainer_coverage(pr, record, roster, users):
    requirements = routing.review_requirements(pr, record, roster, users)
    has_maintainer = (any("Maintainer" in roles for roles in requirements.values()) or
                      bool(users & {roster["lead_maintainer"]}))
    return has_maintainer, requirements


def format_coverage_summary(api, required, retained_approvals, head_approvals, prior_shas, head_sha):
    lines = []
    if required:
        lines.append("Required reviewers: " + ", ".join(f"@{api.login(user)}" for user in sorted(required)))
    extra_approved = retained_approvals - required
    if extra_approved:
        lines.append("Approved module members: " +
                     ", ".join(f"@{api.login(user)}" for user in sorted(extra_approved)))
    prior_only = retained_approvals - head_approvals
    if prior_only:
        compare_note = format_compare_note(api.repository, prior_shas, head_sha)
        lines.append("Retained prior approvals: " +
                     ", ".join(f"@{api.login(user)}" for user in sorted(prior_only)) + compare_note)
    return ("\n\n" + "\n\n".join(lines)) if lines else ""


def module_approval(api, pr, roster, record, reviews):
    if record.get("pending_run_id"):
        return (False, "Invitation update incomplete; retry the invitation workflow" +
                f"\n\n[Retry routing](https://github.com/{api.repository}/actions/runs/{record['pending_run_id']}).", {})
    history = api.pages(f"/issues/{pr['number']}/timeline")
    members = routing.roster_members(roster)
    maintainers = routing.roster_maintainers(roster)
    required = routing.required_reviewers(pr, roster, history)
    retained_approvals, head_approvals, blocking_changes, prior_shas = retained_and_head_approvals(
        pr, reviews, history, members)
    coverage = required | retained_approvals
    if not coverage:
        reason = ("Waiting for module classification; rerun reviewer routing" if not record["classification"]
                  else "At least one invited module member other than the author must remain")
        return False, reason, {}
    coverage_summary = format_coverage_summary(
        api, required, retained_approvals, head_approvals, prior_shas, pr["head"]["sha"])
    if pr_classification(pr, record) is None:
        return (False, "Waiting for module classification of this PR; run reviewer routing manually" +
                coverage_summary, {})
    has_maintainer, requirements = has_maintainer_coverage(pr, record, roster, coverage)
    author_exemptions = routing.review_requirements(pr, record, roster, set())
    if not has_maintainer:
        return (False, "Invite a module Maintainer; only Maintainer authors are exempt" + coverage_summary, {})
    if len(coverage) < 2 and not author_exemptions:
        return (False, "Invite another module member besides the Maintainer; Reviewer authors are not exempt" +
                coverage_summary, {})
    if blocking_changes:
        blockers = ", ".join(f"@{api.login(user)}" for user in sorted(blocking_changes))
        return False, f"Changes requested by {blockers}" + coverage_summary, {}
    missing_required = required - retained_approvals
    if missing_required:
        missing = {"Reviewer": {}, "Maintainer": {}, "Invited reviewer": {}}
        for user in sorted(missing_required):
            assigned = False
            for module, roles in requirements.items():
                entry = roster["modules"][module]
                for role, eligible in (("Reviewer", user in entry["reviewers"]),
                                       ("Maintainer", user == entry["maintainer"])):
                    if role in roles and eligible:
                        missing[role].setdefault(user, []).append(module)
                        assigned = True
            if not assigned:
                missing["Invited reviewer"][user] = []
        pending, details = {}, []
        for role, users in missing.items():
            if users:
                pending[role] = [f"@{api.login(user)}" for user in users]
                details.append(f"- {role}: " + ", ".join(pending[role]))
        reason = "Awaiting approval:\n\n" + "\n".join(details)
        return False, reason + coverage_summary, pending
    head_verifiers = head_approvals if author_exemptions else (head_approvals & maintainers)
    if not head_verifiers:
        if author_exemptions:
            reason = (f"{AWAITING_HEAD_MEMBER_DESCRIPTION}\n\n"
                      "Prior approvals are retained. Approval from a listed module member "
                      "on the current commit will satisfy the gate.")
        else:
            reason = (f"{AWAITING_HEAD_MAINTAINER_DESCRIPTION}\n\n"
                      "Prior approvals are retained. Approval from a listed Maintainer "
                      "on the current commit will satisfy the gate.")
        return False, reason + coverage_summary, {}
    head_coverage = required | head_approvals
    head_has_maintainer, _ = has_maintainer_coverage(pr, record, roster, head_coverage)
    if (not (required - head_approvals) and head_has_maintainer and
            (len(head_coverage) >= 2 or bool(author_exemptions))):
        return True, FULL_PASS_DESCRIPTION + coverage_summary, {}
    verifiers = ", ".join(f"@{api.login(user)}" for user in sorted(head_verifiers))
    reason = (f"{RETAINED_PASS_DESCRIPTION}\n\n"
              f"Current commit approved by {verifiers}.")
    return True, reason + coverage_summary, {}


def refresh(api, number):
    pr = api.request("GET", f"/pulls/{number}")
    if (pr["state"] != "open" or pr["draft"] or pr["base"]["repo"]["full_name"] != api.repository or
            (pr["base"]["ref"] != routing.WORKFLOW_BRANCH and not pr["base"]["ref"].startswith("release/"))):
        return
    # Match PCCL Tests Gate: a status on the test merge makes GitHub require checks there instead.
    sha = pr["head"]["sha"]
    status = next((item for item in api.pages(f"/commits/{sha}/statuses") if item["context"] == CHECK), {})
    if (status.get("state"), status.get("description")) in {
            ("pending", routing.UPDATE_PENDING), ("error", routing.UPDATE_FAILED)}:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            output.write(f"PR #{number}: module update did not finish. Rerun the workflow linked from {CHECK}.\n")
        return
    publish_status(api, sha, "pending", "Checking required reviewers' approvals")
    try:
        roster, _ = routing.load_config()
        reviews = api.pages(f"/pulls/{number}/reviews")
        record = saved_review_state(api, number)
        ready, reason, pending = module_approval(api, pr, roster, record, reviews)
        if ready:
            verify_review_trigger(api, sha)
        description = ("Awaiting " + "; ".join(f"{role} approval: {', '.join(users)}"
                                              for role, users in pending.items()) if pending else reason.split("\n", 1)[0])
        if len(description) > 140:
            description = ("Awaiting " + "; ".join(f"{role} approval: {len(users)}"
                                                  for role, users in pending.items()) + "; see Details"
                           if pending else description[:127] + "; see Details")
        publish_status(api, sha, "success" if ready else "pending", description)
        classification = pr_classification(pr, record)
        summary = (routing.classification_summary(pr, classification) if classification else
                   f"### Module classification · PR #{number}\n\n- Current HEAD: `{sha}`\n\n"
                   "No classification for this PR; run reviewer routing manually.\n")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            output.write(summary + f"\n### Approval status\n\n{reason}\n")
    except Exception:
        publish_status(api, sha, "error", "Could not verify module approvals. See workflow logs")
        raise


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "refresh"
    if mode not in {"identify", "refresh"}:
        raise ValueError("Use identify or refresh")
    repository = os.environ["GITHUB_REPOSITORY"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        if os.environ["GITHUB_REF"] != f"refs/heads/{routing.WORKFLOW_BRANCH}":
            raise ValueError("Approval refresh must run from the trusted default branch")
        number = int(event["inputs"]["pr_number"])
        if number <= 0:
            raise ValueError("Invalid PR number")
    else:
        number = event_pr_number(event["workflow_run"], repository)
    if mode == "identify":
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write(f"pr_number={number}\n")
        return
    api = reviewer_api.GitHub(repository, os.environ["GITHUB_TOKEN"])
    refresh(api, number)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
