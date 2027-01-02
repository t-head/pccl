"""Detect unresolved high-risk findings raised by automated AI reviewers."""

from dataclasses import dataclass
import re

COPILOT_REVIEWER_LOGINS = frozenset({"copilot-pull-request-reviewer[bot]"})

_COPILOT_OVERVIEW_MARKERS = ("<!-- ccr-overview-v2 -->", "copilot-code-review/")
_NO_OPEN_ISSUES_RE = re.compile(r"\*\*No open issues\*\*", re.IGNORECASE)
_OPEN_ISSUES_DETAILS_RE = re.compile(
    r"<details\b[^>]*>\s*<summary>\s*<strong>\s*\d+\s+open issues?\s*</strong>\s*</summary>(.*?)</details>",
    re.IGNORECASE | re.DOTALL,
)
_SEVERITY_ALT_RE = re.compile(r'alt="(High|Critical)\s+severity"', re.IGNORECASE)
_SEVERITY_ICON_RE = re.compile(
    r"copilot-code-review/(high|critical)-v\d+-(?:dark|light)\.(?:svg|png)",
    re.IGNORECASE,
)
_DISCUSSION_LINK_RE = re.compile(
    r"\[([^\]]+)\]\((https://github\.com/[^)\s]+#discussion_r(\d+))\)"
)

_REVIEW_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          isResolved
          comments(first: 1) {
            nodes {
              databaseId
            }
          }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class HighRiskFinding:
    reviewer: str
    severity: str
    comment_id: int
    title: str
    url: str


def _review_login(review):
    return ((review.get("user") or {}).get("login") or "").strip().lower()


def _review_sort_key(review):
    return (review.get("submitted_at") or "", review.get("id") or 0)


def _is_copilot_overview(review):
    if _review_login(review) not in COPILOT_REVIEWER_LOGINS:
        return False
    body = review.get("body") or ""
    return any(marker in body for marker in _COPILOT_OVERVIEW_MARKERS)


def _open_issues_section(body):
    if _NO_OPEN_ISSUES_RE.search(body):
        return ""
    match = _OPEN_ISSUES_DETAILS_RE.search(body)
    return match.group(1) if match else body


def parse_copilot_high_risk_findings(reviews):
    """Extract High/Critical findings from the latest Copilot overview review."""
    overviews = [review for review in reviews if _is_copilot_overview(review)]
    if not overviews:
        return []
    latest = max(overviews, key=_review_sort_key)
    section = _open_issues_section(latest.get("body") or "")
    if not section:
        return []
    reviewer = (latest.get("user") or {}).get("login", "copilot-pull-request-reviewer[bot]")

    findings = []
    seen_ids = set()
    for line in section.splitlines():
        severity_match = _SEVERITY_ALT_RE.search(line) or _SEVERITY_ICON_RE.search(line)
        if not severity_match:
            continue
        link_match = _DISCUSSION_LINK_RE.search(line)
        if not link_match:
            continue
        comment_id = int(link_match.group(3))
        if comment_id in seen_ids:
            continue
        seen_ids.add(comment_id)
        findings.append(
            HighRiskFinding(
                reviewer=reviewer,
                severity=severity_match.group(1).lower(),
                comment_id=comment_id,
                title=link_match.group(1).strip(),
                url=link_match.group(2).strip(),
            )
        )
    return findings


def fetch_review_thread_states(api, pr_number, *, max_pages=30):
    """Return {root_comment_database_id: is_resolved} for all review threads on the PR."""
    owner, name = api.repository.split("/", 1)
    states = {}
    cursor = None
    for _ in range(max_pages):
        data = api.graphql(
            _REVIEW_THREADS_QUERY,
            {"owner": owner, "name": name, "number": pr_number, "cursor": cursor},
        )
        pr_data = (data.get("repository") or {}).get("pullRequest") or {}
        threads = pr_data.get("reviewThreads") or {}
        for node in threads.get("nodes") or []:
            comments = ((node.get("comments") or {}).get("nodes")) or []
            if not comments:
                continue
            comment_id = comments[0].get("databaseId")
            if isinstance(comment_id, int):
                states[comment_id] = bool(node.get("isResolved"))
        page_info = threads.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            return states
        cursor = page_info.get("endCursor")
        if not cursor:
            raise ValueError("GitHub reviewThreads pagination returned no cursor")
    raise ValueError("GitHub reviewThreads pagination limit reached")


def unresolved_high_risk_findings(api, pr_number, reviews, *, thread_states=None):
    """Return High/Critical AI review findings whose discussion threads remain unresolved."""
    findings = parse_copilot_high_risk_findings(reviews)
    if not findings:
        return []
    if thread_states is None:
        thread_states = fetch_review_thread_states(api, pr_number)
    return [
        finding for finding in findings
        if thread_states.get(finding.comment_id) is False
    ]


def format_findings_summary(findings, *, include_heading=True):
    if not findings:
        return ""
    lines = ["Unresolved high-risk AI review findings:"] if include_heading else []
    for finding in findings:
        lines.append(
            f"- [{finding.severity.capitalize()}] [{finding.title}]({finding.url}) ({finding.reviewer})"
        )
    lines.append(
        "Address each finding and resolve its conversation thread, then approve or rerun `PCCL Review Gate`."
    )
    return "\n".join(lines)
