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
REAPPROVAL_DESCRIPTION = "Re-approved by a Maintainer after prior full gate approval"
AWAITING_REAPPROVAL_DESCRIPTION = "Awaiting Maintainer re-approval on current commit"
REVIEW_TRIGGER = ".github/workflows/review-event.yml"
GATE_SOURCES = {".github/workflows/review-gate.yml": {"workflow_run", "workflow_dispatch"}}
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


def commit_approvals(pr, reviews, commit_id, stale_approved_ids, before=None):
    """Reconstruct non-author approvals for an earlier commit, excluding manual dismissals."""
    decisions = {}
    for review in sorted(reviews, key=lambda item: (item.get("submitted_at") or "", item["id"])):
        user = review.get("user") or {}
        submitted_at = review.get("submitted_at")
        if (review.get("commit_id") != commit_id or
                user.get("type") != "User" or
                user.get("id") == pr["user"]["id"] or
                (before is not None and (not submitted_at or submitted_at > before))):
            continue
        state = review.get("state")
        if state == "APPROVED" or (state == "DISMISSED" and review["id"] in stale_approved_ids):
            decisions[user["id"]] = "APPROVED"
        elif state in {"CHANGES_REQUESTED", "DISMISSED"}:
            decisions[user["id"]] = state
    return {user_id for user_id, state in decisions.items() if state == "APPROVED"}


def verified_full_gate_pass(api, pr, commit_id):
    """Return the pass timestamp if a trusted review-gate run for this PR passed commit_id."""
    if not isinstance(commit_id, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_id):
        return None
    statuses = [item for item in api.pages(f"/commits/{commit_id}/statuses")
                if item.get("context") == CHECK]
    if not statuses:
        return None
    latest = max(statuses, key=lambda item: (item.get("created_at") or "", item.get("id") or 0))
    creator = latest.get("creator") or {}
    if not (creator.get("id") == routing.GITHUB_ACTIONS_BOT_ID and
            creator.get("type") == "Bot" and
            latest.get("state") == "success" and
            latest.get("description") == FULL_PASS_DESCRIPTION):
        return None
    target_url = latest.get("target_url") or ""
    match = re.fullmatch(rf"https://github\.com/{re.escape(api.repository)}/actions/runs/([1-9][0-9]*)", target_url)
    if not match:
        return None
    try:
        run = api.request("GET", f"/actions/runs/{match[1]}")
    except reviewer_api.GitHubError as error:
        if error.status == 404:
            return None
        raise
    if (not isinstance(run, dict) or
            run.get("status") != "completed" or
            run.get("conclusion") != "success" or
            run.get("head_branch") != routing.WORKFLOW_BRANCH):
        return None
    try:
        if event_pr_number(run, api.repository, GATE_SOURCES) != pr["number"]:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    passed_at = latest.get("created_at")
    return passed_at if isinstance(passed_at, str) and passed_at else None


def invitations_at_pass(history, passed_at, members, author):
    """Return invitees active at passed_at and the subset still eligible for stale-approval waiver."""
    prior_requested, later_events = set(), []
    events = [event for event in history
              if event.get("event") in {"review_requested", "review_request_removed"}
              and (event.get("requested_reviewer") or {}).get("type") == "User"]
    for event in sorted(events, key=lambda item: (item.get("created_at") or "", item.get("id") or 0)):
        user_id = event["requested_reviewer"]["id"]
        if user_id not in members or user_id == author:
            continue
        created_at = event.get("created_at") or ""
        if created_at and created_at <= passed_at:
            if event["event"] == "review_requested":
                prior_requested.add(user_id)
            else:
                prior_requested.discard(user_id)
        else:
            later_events.append((event, user_id))
    waivable = set(prior_requested)
    for event, user_id in later_events:
        actor = event.get("actor") or {}
        is_automation = actor.get("id") == routing.GITHUB_ACTIONS_BOT_ID and actor.get("type") == "Bot"
        if event["event"] == "review_request_removed" or not is_automation:
            waivable.discard(user_id)
    return prior_requested, waivable


def has_maintainer_coverage(pr, record, roster, users):
    requirements = routing.review_requirements(pr, record, roster, users)
    has_maintainer = (any("Maintainer" in roles for roles in requirements.values()) or
                      bool(users & {roster["lead_maintainer"]}))
    return has_maintainer, requirements


def prior_full_approval(api, pr, roster, record, reviews, history, members, author_exemptions):
    """Find the most recent earlier commit that met the full review gate for this PR."""
    head_sha = pr["head"]["sha"]
    stale_approved_ids = stale_dismissed_approvals(history)
    member_verdicts = {user_id: review for user_id, review in routing.latest_review_verdicts(pr, reviews).items()
                       if user_id in members}
    if any(review["state"] == "CHANGES_REQUESTED" or
           (review["state"] == "DISMISSED" and review["id"] not in stale_approved_ids)
           for review in member_verdicts.values()):
        return None, set()
    candidate_times = {}
    for review in reviews:
        commit_id = review.get("commit_id")
        user = review.get("user") or {}
        if (commit_id and commit_id != head_sha and
                user.get("type") == "User" and
                user.get("id") != pr["user"]["id"] and
                review.get("state") in {"APPROVED", "DISMISSED"}):
            stamp = (review.get("submitted_at") or "", review["id"])
            if stamp > candidate_times.get(commit_id, ("", 0)):
                candidate_times[commit_id] = stamp
    for commit_id, _ in sorted(candidate_times.items(), key=lambda item: item[1], reverse=True):
        candidate_members = commit_approvals(pr, reviews, commit_id, stale_approved_ids) & members
        if not candidate_members:
            continue
        candidate_has_maintainer, _ = has_maintainer_coverage(pr, record, roster, candidate_members)
        if not candidate_has_maintainer or (len(candidate_members) < 2 and not author_exemptions):
            continue
        passed_at = verified_full_gate_pass(api, pr, commit_id)
        if not passed_at:
            continue
        prior_approvals = commit_approvals(pr, reviews, commit_id, stale_approved_ids, before=passed_at)
        prior_members = prior_approvals & members
        prior_has_maintainer, _ = has_maintainer_coverage(pr, record, roster, prior_members)
        if not prior_has_maintainer or (len(prior_members) < 2 and not author_exemptions):
            continue
        prior_requested, waivable = invitations_at_pass(history, passed_at, members, pr["user"]["id"])
        if not prior_requested <= prior_approvals:
            continue
        return commit_id, waivable & prior_approvals
    return None, set()


def format_coverage_summary(api, required, approved_members):
    lines = []
    if required:
        lines.append("Required reviewers: " + ", ".join(f"@{api.login(user)}" for user in sorted(required)))
    extra_approved = approved_members - required
    if extra_approved:
        lines.append("Approved module members: " +
                     ", ".join(f"@{api.login(user)}" for user in sorted(extra_approved)))
    return ("\n\n" + "\n\n".join(lines)) if lines else ""


def module_approval(api, pr, roster, record, approvals, reviews=None):
    if record.get("pending_run_id"):
        return (False, "Invitation update incomplete; retry the invitation workflow" +
                f"\n\n[Retry routing](https://github.com/{api.repository}/actions/runs/{record['pending_run_id']}).", {})
    history = api.pages(f"/issues/{pr['number']}/timeline")
    members = routing.roster_members(roster)
    maintainers = routing.roster_maintainers(roster)
    required = routing.required_reviewers(pr, roster, history)
    approved_members = approvals & members
    coverage = required | approved_members
    if not coverage:
        reason = ("Waiting for module classification; rerun reviewer routing" if not record["classification"]
                  else "At least one invited module member other than the author must remain")
        return False, reason, {}
    coverage_summary = format_coverage_summary(api, required, approved_members)
    if pr_classification(pr, record) is None:
        return (False, "Waiting for module classification of this PR; run reviewer routing manually" +
                coverage_summary, {})
    has_maintainer, requirements = has_maintainer_coverage(pr, record, roster, coverage)
    author_exemptions = routing.review_requirements(pr, record, roster, set())
    meets_full_coverage = has_maintainer and (len(coverage) >= 2 or bool(author_exemptions))
    missing_required = required - approvals
    if meets_full_coverage and not missing_required:
        return True, FULL_PASS_DESCRIPTION + coverage_summary, {}
    if reviews is not None:
        prior_sha, waived_invitees = prior_full_approval(
            api, pr, roster, record, reviews, history, members, author_exemptions)
        if prior_sha is not None and not (required - approvals - waived_invitees):
            compare = f"https://github.com/{api.repository}/compare/{prior_sha[:12]}...{pr['head']['sha'][:12]}"
            reapproving_maintainers = approved_members & maintainers
            if reapproving_maintainers:
                approver_list = ", ".join(f"@{api.login(user)}" for user in sorted(reapproving_maintainers))
                reason = (f"{REAPPROVAL_DESCRIPTION}\n\n"
                          f"Previously met full review gate at `{prior_sha[:12]}` "
                          f"([compare changes]({compare})); current commit re-approved by {approver_list}.")
                return True, reason + coverage_summary, {}
            reason = (f"{AWAITING_REAPPROVAL_DESCRIPTION}\n\n"
                      f"Previously met full review gate at `{prior_sha[:12]}` "
                      f"([compare changes]({compare})). Approval from a module Maintainer on the current commit "
                      "will satisfy the gate.")
            return False, reason + coverage_summary, {}
    if not has_maintainer:
        return (False, "Invite a module Maintainer; only Maintainer authors are exempt" + coverage_summary, {})
    if len(coverage) < 2 and not author_exemptions:
        return (False, "Invite another module member besides the Maintainer; Reviewer authors are not exempt" +
                coverage_summary, {})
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
        approved = routing.current_approvals(pr, reviews)
        record = saved_review_state(api, number)
        ready, reason, pending = module_approval(api, pr, roster, record, approved, reviews)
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
