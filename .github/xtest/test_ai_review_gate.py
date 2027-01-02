# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import ai_review_gate
import maintainer_approval


def copilot_review(body, *, submitted_at="2026-12-28T08:00:00Z", review_id=100,
                   login="copilot-pull-request-reviewer[bot]"):
    return {
        "id": review_id,
        "user": {"login": login, "id": 198982749},
        "state": "COMMENTED",
        "submitted_at": submitted_at,
        "body": body,
    }


SAMPLE_HIGH_AND_MEDIUM = """<!-- ccr-overview-v2 -->

### Changes recommended

<details open>
<summary><strong>3 open issues</strong></summary>

- <picture><source media="(prefers-color-scheme: dark)" srcset="https://github.githubassets.com/static/images/icons/copilot-code-review/high-v2-dark.svg"><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/high-v2-light.png" alt="High severity"></picture> [Preserve cross-graph ordering](https://github.com/t-head/pccl/pull/449#discussion_r5060343122) · New
- <picture><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/medium-v2-light.png" alt="Medium severity"></picture> [Add regression tests](https://github.com/t-head/pccl/pull/449#discussion_r5060343207) · New
- <picture><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/critical-v2-light.png" alt="Critical severity"></picture> [Avoid use-after-free](https://github.com/t-head/pccl/pull/449#discussion_r5060343999) · New
</details>
"""

SAMPLE_WITH_RESOLVED_SECTION = """<!-- ccr-overview-v2 -->

### Changes recommended

<details open>
<summary><strong>1 open issue</strong></summary>

- <picture><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/high-v2-light.png" alt="High severity"></picture> [Active issue](https://github.com/t-head/pccl/pull/449#discussion_r1001) · New
</details>

<details>
<summary><strong>1 resolved issue</strong></summary>

- <picture><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/high-v2-light.png" alt="High severity"></picture> [Already fixed](https://github.com/t-head/pccl/pull/449#discussion_r1002) · Fixed
</details>
"""

SAMPLE_NO_OPEN_ISSUES = """<!-- ccr-overview-v2 -->

### Approval recommended

**No open issues**

<details>
<summary><strong>1 resolved issue</strong></summary>

- <picture><img src="https://github.githubassets.com/static/images/icons/copilot-code-review/high-v2-light.png" alt="High severity"></picture> [Already fixed](https://github.com/t-head/pccl/pull/449#discussion_r1002) · Fixed
</details>
"""


def approval_fixture():
    roster = {
        "lead_maintainer": 1,
        "modules": {
            "core": {
                "name": "Core",
                "description": "Core module",
                "key_files": ["src/"],
                "maintainer": 2,
                "reviewers": [3],
            }
        },
    }
    pr = {
        "number": 449,
        "user": {"id": 99},
        "head": {"sha": "headsha123456"},
        "requested_reviewers": [],
    }
    record = {
        "classification": {
            "pr_number": 449,
            "proposal": {
                "modules": ["core"],
                "additional_modules": [],
                "reason": "Touches core module",
            },
        }
    }
    timeline = [
        {
            "id": 1,
            "created_at": "2026-12-28T06:00:00Z",
            "event": "review_requested",
            "requested_reviewer": {"id": 2, "type": "User"},
        },
        {
            "id": 2,
            "created_at": "2026-12-28T06:01:00Z",
            "event": "review_requested",
            "requested_reviewer": {"id": 3, "type": "User"},
        },
    ]
    reviews = [
        {
            "id": 1,
            "user": {"id": 2, "login": "maint", "type": "User"},
            "state": "APPROVED",
            "commit_id": "headsha123456",
            "submitted_at": "2026-12-28T07:00:00Z",
            "body": "",
        },
        {
            "id": 2,
            "user": {"id": 3, "login": "rev", "type": "User"},
            "state": "APPROVED",
            "commit_id": "headsha123456",
            "submitted_at": "2026-12-28T07:05:00Z",
            "body": "",
        },
        copilot_review(SAMPLE_HIGH_AND_MEDIUM),
    ]
    return roster, pr, record, timeline, reviews


class FakeApi:
    repository = "t-head/pccl"

    def __init__(self, *, timeline=None, graphql_pages=None, logins=None):
        self.timeline = list(timeline or [])
        self.graphql_pages = list(graphql_pages or [])
        self.graphql_calls = 0
        self.logins = dict(logins or {})

    def pages(self, path):
        if path.endswith("/timeline"):
            return list(self.timeline)
        raise AssertionError(f"Unexpected REST pages call: {path}")

    def graphql(self, query, variables):
        self.graphql_calls += 1
        if not self.graphql_pages:
            raise AssertionError("Unexpected GraphQL call")
        return self.graphql_pages.pop(0)

    def login(self, user_id):
        return self.logins[user_id]


def graphql_page(nodes, *, has_next=False, end_cursor=None):
    return {
        "repository": {
            "pullRequest": {
                "reviewThreads": {
                    "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor},
                    "nodes": [
                        {"isResolved": resolved, "comments": {"nodes": [{"databaseId": cid}]}}
                        for cid, resolved in nodes
                    ],
                }
            }
        }
    }


class AiReviewGateTests(unittest.TestCase):
    def test_parses_only_high_and_critical_findings(self):
        findings = ai_review_gate.parse_copilot_high_risk_findings(
            [copilot_review(SAMPLE_HIGH_AND_MEDIUM)]
        )
        self.assertEqual(
            [(f.severity, f.comment_id, f.title) for f in findings],
            [
                ("high", 5060343122, "Preserve cross-graph ordering"),
                ("critical", 5060343999, "Avoid use-after-free"),
            ],
        )

    def test_ignores_resolved_section_outside_open_issues_details(self):
        findings = ai_review_gate.parse_copilot_high_risk_findings(
            [copilot_review(SAMPLE_WITH_RESOLVED_SECTION)]
        )
        self.assertEqual([f.comment_id for f in findings], [1001])
        self.assertEqual(
            ai_review_gate.parse_copilot_high_risk_findings([copilot_review(SAMPLE_NO_OPEN_ISSUES)]),
            [],
        )

    def test_uses_latest_copilot_overview_only(self):
        older = copilot_review(
            SAMPLE_HIGH_AND_MEDIUM, submitted_at="2026-12-27T08:00:00Z", review_id=10
        )
        newer = copilot_review(
            SAMPLE_NO_OPEN_ISSUES, submitted_at="2026-12-28T08:00:00Z", review_id=20
        )
        self.assertEqual(ai_review_gate.parse_copilot_high_risk_findings([older, newer]), [])
        self.assertEqual(ai_review_gate.parse_copilot_high_risk_findings([newer, older]), [])

    def test_ignores_non_ai_reviews_and_malformed_lines(self):
        human = copilot_review(SAMPLE_HIGH_AND_MEDIUM, login="alice")
        malformed = copilot_review(
            '<!-- ccr-overview-v2 -->\n- <img alt="High severity"> missing link\n'
        )
        self.assertEqual(ai_review_gate.parse_copilot_high_risk_findings([human, malformed]), [])

    def test_skips_graphql_when_no_high_risk_findings(self):
        api = FakeApi()
        result = ai_review_gate.unresolved_high_risk_findings(
            api, 449, [copilot_review(SAMPLE_NO_OPEN_ISSUES)]
        )
        self.assertEqual(result, [])
        self.assertEqual(api.graphql_calls, 0)

    def test_filters_resolved_and_paginates_graphql_threads(self):
        api = FakeApi(
            graphql_pages=[
                graphql_page([(5060343122, True)], has_next=True, end_cursor="c1"),
                graphql_page([(5060343999, False)], has_next=False),
            ]
        )
        unresolved = ai_review_gate.unresolved_high_risk_findings(
            api, 449, [copilot_review(SAMPLE_HIGH_AND_MEDIUM)]
        )
        self.assertEqual(api.graphql_calls, 2)
        self.assertEqual([f.comment_id for f in unresolved], [5060343999])

    def test_raises_on_graphql_pagination_limit(self):
        api = FakeApi(
            graphql_pages=[graphql_page([(1, False)], has_next=True, end_cursor="c1")]
        )
        with self.assertRaisesRegex(ValueError, "pagination limit reached"):
            ai_review_gate.fetch_review_thread_states(api, 449, max_pages=1)

    def test_module_approval_blocks_on_unresolved_ai_high_risk_and_passes_when_resolved(self):
        roster, pr, record, timeline, reviews = approval_fixture()
        api = FakeApi(timeline=timeline, logins={2: "maint", 3: "rev"})

        ready, reason, pending = maintainer_approval.module_approval(
            api,
            pr,
            roster,
            record,
            reviews,
            thread_states={5060343122: False, 5060343999: True},
        )
        self.assertFalse(ready)
        self.assertEqual(pending, {})
        self.assertIn("Unresolved high-risk AI review finding (1)", reason)
        self.assertIn("discussion_r5060343122", reason)
        self.assertNotIn("discussion_r5060343999", reason)
        self.assertNotIn("Unresolved high-risk AI review findings:", reason)

        ready_after, reason_after, _ = maintainer_approval.module_approval(
            api,
            pr,
            roster,
            record,
            reviews,
            thread_states={5060343122: True, 5060343999: True},
        )
        self.assertTrue(ready_after)
        self.assertIn(maintainer_approval.FULL_PASS_DESCRIPTION, reason_after)

    def test_module_approval_fails_open_when_graphql_errors(self):
        class FailingGraphQLApi(FakeApi):
            def graphql(self, query, variables):
                raise RuntimeError("GraphQL rate limit")

        roster, pr, record, timeline, reviews = approval_fixture()
        api = FailingGraphQLApi(timeline=timeline, logins={2: "maint", 3: "rev"})

        ready, reason, _ = maintainer_approval.module_approval(api, pr, roster, record, reviews)
        self.assertTrue(ready)
        self.assertIn(maintainer_approval.FULL_PASS_DESCRIPTION, reason)
        self.assertIn("failed open", reason)


if __name__ == "__main__":
    unittest.main()
