import base64
import json
import re

import reviewer_api

STATE_BRANCH = "workflow/review"
STATE_README = """# PCCL review assignments

- rotation.json: last Reviewer ID per module.
- assignments/<PR>.json: default reviewer IDs, module classification and any unfinished invitation run ID.

Reviewer choices and rotation are committed together before new invitations. Retries reuse those choices.
An unfinished invitation run blocks approval across commits until synchronization and notification succeed.
Required reviewers and manual cancellations are reconstructed from GitHub's invitation timeline.
Only trusted reviewer-routing automation and authorized maintainers may write this branch. Maintain the module member list
in .github/skills/pccl-review-assignment/modules.json on main. Keep this branch
separate; do not merge or rebase it onto main.
"""


def read_state_file(api, revision, path, optional=False):
    try:
        file = api.request("GET", f"/contents/{path}?ref={revision}")
    except reviewer_api.GitHubError as error:
        if optional and error.status == 404:
            return None
        raise
    if file.get("encoding") == "none":
        # Contents omits large files; the blob SHA pins the same content across branch updates.
        file = api.request("GET", f"/git/blobs/{file['sha']}")
    if file.get("encoding") != "base64":
        raise ValueError(f"Cannot read review state: {path}")
    record = json.loads(base64.b64decode(file["content"]))
    if not isinstance(record, dict):
        raise ValueError("Invalid review state; repair workflow/review before retrying")
    return record


def validate_reviewers(assignments):
    if not isinstance(assignments, dict) or any(
            not re.fullmatch(r"[a-z][a-z0-9-]*", module) or not reviewer_api.valid_user_id(reviewer)
            for module, reviewer in assignments.items()):
        raise ValueError("Invalid Reviewer IDs; repair workflow/review before retrying")


def validate_assignments(record):
    if record is None:
        return {"reviewers": {}, "classification": None}
    if (not isinstance(record, dict) or not isinstance(record.get("reviewers"), dict) or
            (record.get("classification") is not None and not isinstance(record["classification"], dict)) or
            ("pending_run_id" in record and
             (type(record["pending_run_id"]) is not int or record["pending_run_id"] <= 0))):
        raise ValueError("Invalid PR review state; repair workflow/review before retrying")
    validate_reviewers(record["reviewers"])
    return record


def read_pr_assignments(api, number):
    """Read only this PR's record without depending on rotation state."""
    return validate_assignments(read_state_file(api, STATE_BRANCH, f"assignments/{number}.json", optional=True))


def read_assignments(api, number):
    """Read both records at one revision; a missing branch starts the rotation."""
    try:
        revision = api.request("GET", f"/git/ref/heads/{STATE_BRANCH}")["object"]["sha"]
    except reviewer_api.GitHubError as error:
        if error.status == 404:
            return validate_assignments(None), {}, None
        raise
    latest = read_state_file(api, revision, "rotation.json")
    record = validate_assignments(read_state_file(api, revision, f"assignments/{number}.json", optional=True))
    validate_reviewers(latest)
    return record, latest, revision


def save_review_state(api, number, previous, record, latest, revision):
    if record == previous:
        return revision
    new_choices = {module: reviewer for module, reviewer in record["reviewers"].items()
                   if previous["reviewers"].get(module) != reviewer}
    files = {f"assignments/{number}.json": record}
    if new_choices or not revision:
        files["rotation.json"] = {**latest, **new_choices}
    tree = {"tree": [{"path": path, "mode": "100644", "type": "blob",
                       "content": json.dumps(data, indent=2, sort_keys=True) + "\n"}
                      for path, data in files.items()]}
    if revision:
        tree["base_tree"] = api.request("GET", f"/git/commits/{revision}")["tree"]["sha"]
    else:
        # An orphan branch contains only state, with no copy of main's code or workflows.
        tree["tree"].append({"path": "README.md", "mode": "100644", "type": "blob",
                             "content": STATE_README})
    tree_sha = api.request("POST", "/git/trees", tree)["sha"]
    commit = api.request("POST", "/git/commits", {
        "message": f"review: update PR #{number}", "tree": tree_sha,
        "parents": [revision] if revision else []})["sha"]
    if revision:
        # A concurrent edit rejects the update instead of overwriting another allocation.
        api.request("PATCH", f"/git/refs/heads/{STATE_BRANCH}", {"sha": commit, "force": False})
    else:
        api.request("POST", "/git/refs", {"ref": f"refs/heads/{STATE_BRANCH}", "sha": commit})
    return commit
