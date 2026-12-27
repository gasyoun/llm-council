"""Provider-free standard-library tests of the extracted Council helpers."""

import asyncio
import builtins
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from backend.council_packets import (
    build_stage2_review_packet,
    build_stage3_synthesis_messages,
    calculate_aggregate_rankings,
    parse_ranking_from_text,
)


QUESTION = "Toy question"
RESPONSES = [
    {"model": "fixture-beta", "response": "First answer."},
    {"model": "fixture-alpha", "response": "Second answer."},
]
REVIEWS = [
    {"model": "fixture-beta", "ranking": "FINAL RANKING:\n1. Response B\n2. Response A",
     "parsed_ranking": ["Response B", "Response A"]},
    {"model": "fixture-alpha", "ranking": "Response A and Response B",
     "parsed_ranking": ["Response A", "Response B"]},
]
MAPPING = {"Response A": "fixture-beta", "Response B": "fixture-alpha"}

# Exact original Council provider arguments for these synthetic fixtures.
ORIGINAL_STAGE2_SHA256 = "609aed671f70d66fad20fdc68e79645401c9c84256c47339f5edf9443d97ef70"
ORIGINAL_STAGE3_SHA256 = "f1743ff3b35315b1eea13cf7ab2e0bf834f497ea767370e09bd71a19638e76ca"


def message_digest(messages):
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


class PurePacketsTests(unittest.TestCase):
    def test_pure_module_import_does_not_load_provider_or_config(self):
        source = Path(__file__).resolve().parents[1] / "backend" / "council_packets.py"
        spec = importlib.util.spec_from_file_location("_pure_packet_fixture", source)
        module = importlib.util.module_from_spec(spec)
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"config", "openrouter", "dotenv", "httpx", "os", "socket"}:
                self.fail("provider/config/IO import attempted")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            spec.loader.exec_module(module)
            messages, mapping = module.build_stage2_review_packet(QUESTION, RESPONSES)
            context = module.build_stage3_synthesis_messages(QUESTION, RESPONSES, REVIEWS)
            self.assertEqual(module.calculate_aggregate_rankings(REVIEWS, mapping),
                             calculate_aggregate_rankings(REVIEWS, mapping))
        self.assertEqual(message_digest(messages), ORIGINAL_STAGE2_SHA256)
        self.assertEqual(message_digest(context), ORIGINAL_STAGE3_SHA256)

    def test_stage2_original_prompt_labels_and_mapping_separation(self):
        messages, mapping = build_stage2_review_packet(QUESTION, RESPONSES)
        self.assertEqual(mapping, MAPPING)
        self.assertEqual(message_digest(messages), ORIGINAL_STAGE2_SHA256)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        prompt = messages[0]["content"]
        self.assertIn("Response A:\nFirst answer.", prompt)
        self.assertIn("Response B:\nSecond answer.", prompt)
        self.assertNotIn("fixture-beta", prompt)
        self.assertNotIn("fixture-alpha", prompt)

    def test_labeling_not_content_redaction(self):
        supplied = [{"model": "fixture-model", "response": "I mention fixture-model."}]
        messages, mapping = build_stage2_review_packet("Preserve the text.", supplied)
        self.assertEqual(mapping, {"Response A": "fixture-model"})
        self.assertIn("I mention fixture-model.", messages[0]["content"])

    def test_reordering_builds_new_mapping_and_packet(self):
        original = build_stage2_review_packet(QUESTION, RESPONSES)
        reversed_responses = list(reversed(RESPONSES))
        messages, mapping = build_stage2_review_packet(QUESTION, reversed_responses)
        self.assertEqual(mapping, {"Response A": "fixture-alpha", "Response B": "fixture-beta"})
        self.assertNotEqual(messages, original[0])
        self.assertEqual(original[1], MAPPING)

    def test_builders_are_deterministic_and_do_not_mutate_input(self):
        original = copy.deepcopy((RESPONSES, REVIEWS))
        stage2 = build_stage2_review_packet(QUESTION, RESPONSES)
        stage3 = build_stage3_synthesis_messages(QUESTION, RESPONSES, REVIEWS)
        first_messages, first_mapping = stage2
        first_messages[0]["content"] = "changed returned packet"
        first_mapping.clear()
        stage3[0]["content"] = "changed returned context"
        fresh, mapping = build_stage2_review_packet(QUESTION, RESPONSES)
        self.assertEqual(message_digest(fresh), ORIGINAL_STAGE2_SHA256)
        self.assertEqual(mapping, MAPPING)
        self.assertEqual(message_digest(build_stage3_synthesis_messages(
            QUESTION, RESPONSES, REVIEWS)), ORIGINAL_STAGE3_SHA256)
        self.assertEqual((RESPONSES, REVIEWS), original)

    def test_stage3_original_context_and_its_nonanonymous_scope(self):
        context = build_stage3_synthesis_messages(QUESTION, RESPONSES, REVIEWS)
        self.assertEqual(message_digest(context), ORIGINAL_STAGE3_SHA256)
        prompt = context[0]["content"]
        self.assertIn("Model: fixture-beta\nResponse: First answer.", prompt)
        self.assertIn("Model: fixture-alpha\nRanking: Response A and Response B", prompt)

    def test_empty_stage2_retains_original_shape(self):
        messages, mapping = build_stage2_review_packet(QUESTION, [])
        self.assertEqual(mapping, {})
        self.assertEqual(len(messages), 1)
        self.assertIn("Question: Toy question", messages[0]["content"])

    def test_external_review_text_uses_original_parser_and_aggregate(self):
        externally_supplied = [
            {"model": "fixture-reviewer-1", "ranking": REVIEWS[0]["ranking"]},
            {"model": "fixture-reviewer-2", "ranking": "FINAL RANKING:\n1. Response B\n2. Response A"},
        ]
        for row in externally_supplied:
            row["parsed_ranking"] = parse_ranking_from_text(row["ranking"])
        self.assertEqual(externally_supplied[0]["parsed_ranking"], ["Response B", "Response A"])
        self.assertEqual(calculate_aggregate_rankings(externally_supplied, MAPPING), [
            {"model": "fixture-alpha", "average_rank": 1.0, "rankings_count": 2},
            {"model": "fixture-beta", "average_rank": 2.0, "rankings_count": 2},
        ])
        # Preserve legacy fallback, including an unformatted ranking.
        self.assertEqual(parse_ranking_from_text("Response A and Response B"), ["Response A", "Response B"])
        self.assertEqual(parse_ranking_from_text("unranked text"), [])


class CompatibilityTests(unittest.TestCase):
    def load_council(self, *, all_failed=False, chairman_failed=False):
        """Load the original provider-facing wrapper with only inert stubs."""
        root = Path(__file__).resolve().parents[1] / "backend"
        pkgname = "_council_fixture"
        pkg = types.ModuleType(pkgname)
        pkg.__path__ = [str(root)]
        config = types.ModuleType(pkgname + ".config")
        config.COUNCIL_MODELS = ["fixture-beta", "fixture-alpha", "fixture-missing"]
        config.CHAIRMAN_MODEL = "fixture-chair"
        openrouter = types.ModuleType(pkgname + ".openrouter")
        calls = []

        async def parallel(models, messages):
            calls.append(("parallel", models, copy.deepcopy(messages)))
            if all_failed:
                return {"fixture-beta": None}
            if messages[0]["content"] == QUESTION:
                return {
                    "fixture-beta": {"content": RESPONSES[0]["response"]},
                    "fixture-alpha": {"content": RESPONSES[1]["response"]},
                    "fixture-missing": None,
                }
            return {
                "fixture-beta": {"content": REVIEWS[0]["ranking"]},
                "fixture-alpha": {"content": REVIEWS[1]["ranking"]},
                "fixture-missing": None,
            }

        async def one(model, messages, **kwargs):
            calls.append(("one", model, copy.deepcopy(messages)))
            return None if chairman_failed else {"content": "Fixture synthesis."}

        openrouter.query_models_parallel = parallel
        openrouter.query_model = one
        stubs = {pkgname: pkg, pkgname + ".config": config, pkgname + ".openrouter": openrouter}
        spec = importlib.util.spec_from_file_location(pkgname + ".council", root / "council.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module, calls

    def test_original_stage2_provider_wrapper_reuses_same_packet(self):
        module, calls = self.load_council()
        results, mapping = asyncio.run(module.stage2_collect_rankings(QUESTION, RESPONSES))
        self.assertEqual(results, REVIEWS)
        self.assertEqual(mapping, MAPPING)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][2], build_stage2_review_packet(QUESTION, RESPONSES)[0])
        self.assertEqual(message_digest(calls[0][2]), ORIGINAL_STAGE2_SHA256)

    def test_original_stage3_wrapper_and_fallback(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                module, calls = self.load_council(chairman_failed=fail)
                result = asyncio.run(module.stage3_synthesize_final(QUESTION, RESPONSES, REVIEWS))
                self.assertEqual(result, {
                    "model": "fixture-chair",
                    "response": "Error: Unable to generate final synthesis." if fail else "Fixture synthesis.",
                })
                self.assertEqual(len(calls), 1)
                self.assertEqual(message_digest(calls[0][2]), ORIGINAL_STAGE3_SHA256)

    def test_original_full_flow_and_public_parse_names(self):
        module, calls = self.load_council()
        one, two, three, metadata = asyncio.run(module.run_full_council(QUESTION))
        self.assertEqual((one, two), (RESPONSES, REVIEWS))
        self.assertEqual(three, {"model": "fixture-chair", "response": "Fixture synthesis."})
        self.assertEqual(metadata["label_to_model"], MAPPING)
        self.assertEqual(metadata["aggregate_rankings"], calculate_aggregate_rankings(REVIEWS, MAPPING))
        self.assertEqual(module.parse_ranking_from_text(REVIEWS[0]["ranking"]), ["Response B", "Response A"])
        self.assertEqual(module.calculate_aggregate_rankings(REVIEWS, MAPPING), metadata["aggregate_rankings"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(message_digest(calls[1][2]), ORIGINAL_STAGE2_SHA256)
        self.assertEqual(message_digest(calls[2][2]), ORIGINAL_STAGE3_SHA256)

    def test_original_full_flow_no_responses_does_not_start_other_stages(self):
        module, calls = self.load_council(all_failed=True)
        one, two, three, metadata = asyncio.run(module.run_full_council(QUESTION))
        self.assertEqual((one, two, metadata), ([], [], {}))
        self.assertEqual(three["model"], "error")
        self.assertEqual(len(calls), 1)


from backend.council_packets import (
    ASYNC_REVIEW_VERSION,
    build_async_review_snapshot,
    build_async_review_messages,
    project_async_reviews,
    build_async_synthesis_messages,
)


class AsyncReviewTests(unittest.TestCase):
    def snapshot(self, responses=None, reviewers=("reviewer-b", "reviewer-a")):
        return build_async_review_snapshot(QUESTION, RESPONSES if responses is None else responses, reviewers)

    def receipt(self, snapshot, reviewer="reviewer-a", event="event-a", **changes):
        return {"version": ASYNC_REVIEW_VERSION, "snapshot_sha256": snapshot.snapshot_sha256,
                "event_id": event, "reviewer_id": reviewer,
                "ranking": "Toy evaluation.\nFINAL RANKING:\n1. Response B\n2. Response A"} | changes

    def test_snapshot_binding(self):
        responses = copy.deepcopy(RESPONSES)
        reviewers = ["reviewer-b", "reviewer-a"]
        snap = self.snapshot(responses, reviewers)
        digest = snap.snapshot_sha256
        self.assertEqual(snap.expected_reviewers, ("reviewer-a", "reviewer-b"))
        self.assertEqual(self.snapshot(reviewers=list(reversed(reviewers))), snap)
        self.assertNotEqual(build_async_review_snapshot(QUESTION + "\n", responses, reviewers).snapshot_sha256, digest)
        self.assertNotEqual(self.snapshot(list(reversed(responses)), reviewers).snapshot_sha256, digest)
        self.assertNotEqual(self.snapshot(reviewers=("reviewer-a",)).snapshot_sha256, digest)
        responses[0]["response"] += " changed"
        reviewers.append("reviewer-c")
        self.assertEqual(snap.responses[0][1], RESPONSES[0]["response"])
        self.assertNotEqual(self.snapshot(responses, reviewers).snapshot_sha256, digest)
        with self.assertRaises(AttributeError):
            snap.question = "changed"
        self.assertEqual(build_async_review_messages(snap), build_stage2_review_packet(QUESTION, RESPONSES))

    def test_response_bounds_and_roster(self):
        def responses(n):
            return [{"model": f"fixture-{i}", "response": f"Answer {i}"} for i in range(n)]
        for n in (0, 1, 27):
            with self.assertRaises(ValueError):
                self.snapshot(responses(n))
        snap = self.snapshot(responses(26), ("reviewer-a",))
        _, mapping = build_async_review_messages(snap)
        self.assertEqual(list(mapping), [f"Response {chr(65+i)}" for i in range(26)])
        ranking = "FINAL RANKING:\n" + "\n".join(f"{i}. {label}" for i, label in enumerate(mapping, 1))
        self.assertEqual(project_async_reviews(snap,[self.receipt(snap, ranking=ranking)])["status"], "COMPLETE")
        for rosters in ([], ["reviewer-a", "reviewer-a"], "reviewer-a", [True],
                        ["bad reviewer"], ["UNKNOWN"], [{"id":"reviewer-a"}]):
            with self.assertRaises(ValueError):
                self.snapshot(reviewers=rosters)
        with self.assertRaises(ValueError):
            self.snapshot([RESPONSES[0]]*2)
        with self.assertRaises(ValueError):
            self.snapshot([RESPONSES[0], {"model":"x","response":1}])

    def test_late_completion(self):
        snap = self.snapshot()
        a = self.receipt(snap)
        b = self.receipt(snap, "reviewer-b", "event-b")
        pending = project_async_reviews(snap, [a])
        self.assertEqual((pending["status"], pending["pending_reviewers"], pending["aggregate_rankings"]),
                         ("PENDING", ["reviewer-b"], []))
        with self.assertRaises(ValueError):
            build_async_synthesis_messages(snap, [a])
        done = project_async_reviews(snap, [b, a])
        self.assertEqual((done["status"], done["pending_reviewers"]), ("COMPLETE", []))
        self.assertEqual(done["aggregate_rankings"], calculate_aggregate_rankings(done["reviews"], MAPPING))
        self.assertEqual(build_async_synthesis_messages(snap, [b,a]),
                         build_stage3_synthesis_messages(QUESTION, RESPONSES, done["reviews"]))
        self.assertFalse(done["author_authenticated"] or done["operational_authority"])

    def test_replay(self):
        snap = self.snapshot()
        a, b = self.receipt(snap), self.receipt(snap, "reviewer-b", "event-b")
        baseline = project_async_reviews(snap,[a,b])
        repeated = project_async_reviews(snap,[b,a,b,a,a])
        self.assertEqual(repeated.pop("duplicate_replays"), 3)
        baseline.pop("duplicate_replays")
        self.assertEqual(repeated, baseline)

    def test_conflicts(self):
        snap = self.snapshot()
        a = self.receipt(snap)
        for peer in (dict(a, ranking="FINAL RANKING:\n1. Response A\n2. Response B"),
                     dict(a, reviewer_id="reviewer-b"), dict(a, event_id="event-b")):
            with self.subTest(peer=peer):
                r = project_async_reviews(snap,[a,peer])
                self.assertEqual((r["status"], r["reviews"], r["aggregate_rankings"]), ("HOLD", [], []))
                self.assertEqual(r, project_async_reviews(snap,[peer,a]))

    def test_malformed_peer_and_stale_peer(self):
        snap = self.snapshot()
        a = self.receipt(snap)
        malformed = dict(a, ranking="Response A and Response B")
        r = project_async_reviews(snap,[a,malformed])
        self.assertEqual((r["status"],r["conflicting_events"],r["rejected"]),
                         ("HOLD",["event-a"],{"MALFORMED_RANKING":1}))
        old_snap = self.snapshot(list(reversed(RESPONSES)))
        stale = self.receipt(old_snap)
        r = project_async_reviews(snap,[a,stale])
        self.assertEqual((r["status"],r["rejected"],[x["event_id"] for x in r["reviews"]]),
                         ("PENDING",{"STALE_SNAPSHOT":1},["event-a"]))

    def test_rejected_receipts(self):
        snap = self.snapshot()
        stale = self.receipt(self.snapshot(reviewers=("reviewer-a",)))
        unknown = self.receipt(snap,"foreign","event-foreign")
        malformed = [None, {}, self.receipt(snap,version=True),
                     self.receipt(snap,snapshot_sha256="bad"),
                     self.receipt(snap,event_id="forbidden id"),
                     self.receipt(snap,extra="field")]
        r=project_async_reviews(snap,[stale,unknown,*malformed])
        self.assertEqual((r["status"],r["reviews"]),("PENDING",[]))
        self.assertEqual(r["rejected"],{"MALFORMED":len(malformed),"STALE_SNAPSHOT":1,"UNKNOWN_REVIEWER":1})
        with self.assertRaises(ValueError):
            project_async_reviews(snap,None)

    def test_strict_ranking(self):
        snap=self.snapshot(reviewers=("reviewer-a",))
        bad=["Response A and Response B","FINAL RANKING:\n1. Response A",
             "FINAL RANKING:\n1. Response A\n2. Response A",
             "FINAL RANKING:\n1. Response A\n2. Response C",
             "FINAL RANKING:\n2. Response A\n1. Response B",
             "FINAL RANKING:\n1. Response A extra\n2. Response B",
             "FINAL RANKING:\n1. Response A\n2. Response B\nExtra",
             "Quoted FINAL RANKING: heading\nFINAL RANKING:\n1. Response A\n2. Response B",
             "FINAL RANKING:\u20281. Response A\u20282. Response B", None]
        for ranking in bad:
            r=project_async_reviews(snap,[self.receipt(snap,ranking=ranking)])
            self.assertEqual((r["status"],r["rejected"]),("PENDING",{"MALFORMED_RANKING":1}),ranking)
        correct="Evaluation.\r\nFINAL RANKING:\r\n1. Response A\r\n2. Response B\r\n"
        self.assertEqual(project_async_reviews(snap,[self.receipt(snap,ranking=correct)])["status"],"COMPLETE")

    def test_invalid_snapshot(self):
        snap=self.snapshot()
        for changed in (snap._replace(question="changed"),snap._replace(version=2),
                        snap._replace(snapshot_sha256="0"*64),
                        snap._replace(expected_reviewers=("reviewer-a",)),
                        snap._replace(responses=tuple(reversed(snap.responses))), {}):
            with self.assertRaises(ValueError):
                project_async_reviews(changed,[])
        with self.assertRaises(ValueError):
            build_async_review_messages({})

    def test_no_mutation(self):
        snap=self.snapshot()
        receipts=[self.receipt(snap),self.receipt(snap,"reviewer-b","event-b"),
                  self.receipt(snap,"foreign","foreign-event")]
        before=copy.deepcopy(receipts)
        first=project_async_reviews(snap,receipts)
        self.assertEqual((first["status"],first["rejected"]),("COMPLETE",{"UNKNOWN_REVIEWER":1}))
        first["reviews"][0]["ranking"]="changed returned projection"
        second=project_async_reviews(snap,receipts)
        self.assertEqual(receipts,before)
        self.assertNotEqual(first,second)



if __name__ == "__main__":
    unittest.main()
