"""Invented blind-review ballots: test label/order invariance, not model quality."""
from itertools import permutations
import unittest

from backend.council_packets import (
    ASYNC_REVIEW_VERSION,
    build_async_review_messages,
    build_async_review_snapshot,
    project_async_reviews,
)


class BlindReviewOrderFixture(unittest.TestCase):
    def test_disagreeing_ballots_keep_semantic_scores_through_all_orders(self):
        # The question, answers and votes below are authored fixtures. There
        # is no real reviewer, model call, authority, or budget measurement.
        answers = {
            "toy-explained": "Nine: two plus three plus four equals nine.",
            "toy-short": "Nine.",
            "toy-wrong": "Eight.",
        }
        ballots = {
            "reviewer-one": ("toy-explained", "toy-short", "toy-wrong"),
            "reviewer-two": ("toy-explained", "toy-wrong", "toy-short"),
            "reviewer-three": ("toy-short", "toy-explained", "toy-wrong"),
        }
        # Independent fixed oracle: ranks (1,1,2), (2,3,1), (3,2,3).
        expected = [
            {"model": "toy-explained", "average_rank": 1.33, "rankings_count": 3},
            {"model": "toy-short", "average_rank": 2.0, "rankings_count": 3},
            {"model": "toy-wrong", "average_rank": 2.67, "rankings_count": 3},
        ]
        digests = set()
        cases = 0
        for answer_order in permutations(answers):
            stage1 = [{"model": name, "response": answers[name]} for name in answer_order]
            snapshot = build_async_review_snapshot(
                "What is two plus three plus four?", stage1, list(ballots)
            )
            digests.add(snapshot.snapshot_sha256)
            messages, mapping = build_async_review_messages(snapshot)
            # Derive labels from position independently of the returned mapping.
            expected_mapping = {f"Response {chr(65 + i)}": name
                                for i, name in enumerate(answer_order)}
            reverse = {name: label for label, name in expected_mapping.items()}
            self.assertEqual(mapping, expected_mapping)
            for label, name in expected_mapping.items():
                self.assertIn(f"{label}:\n{answers[name]}", messages[0]["content"])
                self.assertNotIn(name, messages[0]["content"])
            receipts = []
            for reviewer, order in ballots.items():
                ranking = "Synthetic evaluation.\nFINAL RANKING:\n" + "\n".join(
                    f"{index}. {reverse[name]}" for index, name in enumerate(order, 1)
                )
                receipts.append({"version": ASYNC_REVIEW_VERSION,
                                 "snapshot_sha256": snapshot.snapshot_sha256,
                                 "event_id": f"event-{reviewer}",
                                 "reviewer_id": reviewer,
                                 "ranking": ranking})
            for arrival in permutations(receipts):
                with self.subTest(answer_order=answer_order,
                                  receipt_order=tuple(row["reviewer_id"] for row in arrival)):
                    actual = project_async_reviews(snapshot, list(arrival))
                    self.assertEqual(actual["status"], "COMPLETE")
                    self.assertEqual(actual["aggregate_rankings"], expected)
                    self.assertEqual(len(actual["reviews"]), 3)
                    self.assertEqual(actual["pending_reviewers"], [])
                    self.assertEqual(actual["rejected"], {})
                    self.assertEqual(actual["duplicate_replays"], 0)
                    self.assertFalse(actual["author_authenticated"])
                    self.assertFalse(actual["operational_authority"])
                    cases += 1
        self.assertEqual(len(digests), 6)
        self.assertEqual(cases, 36)


if __name__ == "__main__":
    unittest.main()
