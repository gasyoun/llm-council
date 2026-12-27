"""Pure prompt and ranking helpers extracted from the original LLM Council.

Import this module directly to prepare packets without loading provider
configuration or sending a request. The caller is responsible for permission
to use the supplied text and send any resulting messages; these helpers grant
no authorization and do not perform IO. The original permissive ranking parser
and aggregator are unchanged; they do not authenticate authors or establish
review completeness.
"""

from typing import List, Dict, Any, Tuple


def build_stage2_review_packet(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    """Return (review messages, coordinator-side label-to-model mapping).

    Keep the mapping separate from reviewer-facing messages. Labels replace
    the supplied model fields as in the original workflow; question/response
    text is unchanged and may itself disclose identity. This is labeling, not
    privacy redaction. Keep the mapping with the exact ordered input snapshot;
    changes to that snapshot require a new packet. Prompt formatting is unchanged.
    """
    # Create anonymized labels for responses (Response A, Response B, etc.)
    labels = [chr(65 + i) for i in range(len(stage1_results))]  # A, B, C, ...

    # Create mapping from label to model name
    label_to_model = {
        f"Response {label}": result['model']
        for label, result in zip(labels, stage1_results)
    }

    # Build the ranking prompt
    responses_text = "\n\n".join([
        f"Response {label}:\n{result['response']}"
        for label, result in zip(labels, stage1_results)
    ])

    ranking_prompt = f"""You are evaluating different responses to the following question:

Question: {user_query}

Here are the responses from different models (anonymized):

{responses_text}

Your task:
1. First, evaluate each response individually. For each response, explain what it does well and what it does poorly.
2. Then, at the very end of your response, provide a final ranking.

IMPORTANT: Your final ranking MUST be formatted EXACTLY as follows:
- Start with the line "FINAL RANKING:" (all caps, with colon)
- Then list the responses from best to worst as a numbered list
- Each line should be: number, period, space, then ONLY the response label (e.g., "1. Response A")
- Do not add any other text or explanations in the ranking section

Example of the correct format for your ENTIRE response:

Response A provides good detail on X but misses Y...
Response B is accurate but lacks depth on Z...
Response C offers the most comprehensive answer...

FINAL RANKING:
1. Response C
2. Response A
3. Response B

Now provide your evaluation and ranking:"""

    messages = [{"role": "user", "content": ranking_prompt}]

    return messages, label_to_model


def build_stage3_synthesis_messages(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    stage2_results: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build the original chairman messages without querying a model.

    This context includes supplied model identities and review text. Use only
    for an authorized synthesis recipient; it is not an anonymized review.
    """
    # Build comprehensive context for chairman
    stage1_text = "\n\n".join([
        f"Model: {result['model']}\nResponse: {result['response']}"
        for result in stage1_results
    ])

    stage2_text = "\n\n".join([
        f"Model: {result['model']}\nRanking: {result['ranking']}"
        for result in stage2_results
    ])

    chairman_prompt = f"""You are the Chairman of an LLM Council. Multiple AI models have provided responses to a user's question, and then ranked each other's responses.

Original Question: {user_query}

STAGE 1 - Individual Responses:
{stage1_text}

STAGE 2 - Peer Rankings:
{stage2_text}

Your task as Chairman is to synthesize all of this information into a single, comprehensive, accurate answer to the user's original question. Consider:
- The individual responses and their insights
- The peer rankings and what they reveal about response quality
- Any patterns of agreement or disagreement

Provide a clear, well-reasoned final answer that represents the council's collective wisdom:"""

    messages = [{"role": "user", "content": chairman_prompt}]

    return messages


def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """
    Parse the FINAL RANKING section from the model's response.

    Args:
        ranking_text: The full text response from the model

    Returns:
        List of response labels in ranked order
    """
    import re

    # Look for "FINAL RANKING:" section
    if "FINAL RANKING:" in ranking_text:
        # Extract everything after "FINAL RANKING:"
        parts = ranking_text.split("FINAL RANKING:")
        if len(parts) >= 2:
            ranking_section = parts[1]
            # Try to extract numbered list format (e.g., "1. Response A")
            # This pattern looks for: number, period, optional space, "Response X"
            numbered_matches = re.findall(r'\d+\.\s*Response [A-Z]', ranking_section)
            if numbered_matches:
                # Extract just the "Response X" part
                return [re.search(r'Response [A-Z]', m).group() for m in numbered_matches]

            # Fallback: Extract all "Response X" patterns in order
            matches = re.findall(r'Response [A-Z]', ranking_section)
            return matches

    # Fallback: try to find any "Response X" patterns in order
    matches = re.findall(r'Response [A-Z]', ranking_text)
    return matches


def calculate_aggregate_rankings(
    stage2_results: List[Dict[str, Any]],
    label_to_model: Dict[str, str]
) -> List[Dict[str, Any]]:
    """
    Calculate aggregate rankings across all models.

    Args:
        stage2_results: Rankings from each model
        label_to_model: Mapping from anonymous labels to model names

    Returns:
        List of dicts with model name and average rank, sorted best to worst
    """
    from collections import defaultdict

    # Track positions for each model
    model_positions = defaultdict(list)

    for ranking in stage2_results:
        ranking_text = ranking['ranking']

        # Parse the ranking from the structured format
        parsed_ranking = parse_ranking_from_text(ranking_text)

        for position, label in enumerate(parsed_ranking, start=1):
            if label in label_to_model:
                model_name = label_to_model[label]
                model_positions[model_name].append(position)

    # Calculate average position for each model
    aggregate = []
    for model, positions in model_positions.items():
        if positions:
            avg_rank = sum(positions) / len(positions)
            aggregate.append({
                "model": model,
                "average_rank": round(avg_rank, 2),
                "rankings_count": len(positions)
            })

    # Sort by average rank (lower is better)
    aggregate.sort(key=lambda x: x['average_rank'])

    return aggregate


# Versioned, provider-free asynchronous review projection. It does not alter
# the existing synchronous helpers above or persist events.
from typing import NamedTuple

ASYNC_REVIEW_VERSION = 1


class AsyncReviewSnapshot(NamedTuple):
    version: int
    question: str
    responses: Tuple[Tuple[str, str], ...]
    expected_reviewers: Tuple[str, ...]
    snapshot_sha256: str


def _async_text(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected nonempty text")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise ValueError("invalid UTF-8 text") from exc
    return value


def _async_id(value):
    import re

    return (type(value) is str
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value) is not None
            and value.upper() not in {"UNKNOWN", "NONE", "NULL", "NA"})


def _snapshot_digest(question, responses, reviewers):
    import hashlib
    import json

    payload = {"version": ASYNC_REVIEW_VERSION, "question": question,
               "responses": responses, "expected_reviewers": reviewers}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_async_review_snapshot(question, stage1_results, expected_reviewers):
    """Freeze exact question, ordered responses and caller-declared roster.

    A changed question, response ordering/content, model label or reviewer
    roster is a new digest. Caller-declared identifiers are not authentication,
    model identity evidence, permission or a quorum policy.
    """
    question = _async_text(question)
    if type(stage1_results) not in (list, tuple) or not 2 <= len(stage1_results) <= 26:
        raise ValueError("expected 2–26 ordered responses")
    responses = []
    for row in stage1_results:
        if type(row) is not dict or set(row) != {"model", "response"}:
            raise ValueError("invalid response shape")
        model, response = _async_text(row["model"]), _async_text(row["response"])
        if not model.isprintable() or model != model.strip():
            raise ValueError("invalid model label")
        responses.append((model, response))
    if len({model for model, _ in responses}) != len(responses):
        raise ValueError("duplicate model labels")
    if (type(expected_reviewers) not in (list, tuple) or not expected_reviewers
            or not all(_async_id(x) for x in expected_reviewers)
            or len(set(expected_reviewers)) != len(expected_reviewers)):
        raise ValueError("invalid expected reviewer roster")
    responses, reviewers = tuple(responses), tuple(sorted(expected_reviewers))
    return AsyncReviewSnapshot(ASYNC_REVIEW_VERSION, question, responses, reviewers,
                               _snapshot_digest(question, responses, reviewers))


def _checked_async_responses(snapshot):
    if type(snapshot) is not AsyncReviewSnapshot or type(snapshot.version) is not int:
        raise ValueError("invalid async snapshot")
    if (type(snapshot.responses) is not tuple or type(snapshot.expected_reviewers) is not tuple
            or any(type(row) is not tuple or len(row) != 2 for row in snapshot.responses)):
        raise ValueError("invalid immutable snapshot shape")
    responses = [{"model": model, "response": text} for model, text in snapshot.responses]
    if build_async_review_snapshot(snapshot.question, responses, snapshot.expected_reviewers) != snapshot:
        raise ValueError("snapshot digest or version mismatch")
    return responses


def build_async_review_messages(snapshot):
    """Reuse the original review prompt; keep the mapping coordinator-side."""
    responses = _checked_async_responses(snapshot)
    return build_stage2_review_packet(snapshot.question, responses)


def _strict_async_ranking(text, labels):
    """Unlike the legacy parser, require exactly one complete final ranking."""
    text = _async_text(text)
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    if text.count("FINAL RANKING:") != 1 or "FINAL RANKING:" not in lines:
        raise ValueError("missing or ambiguous final ranking")
    tail = lines[lines.index("FINAL RANKING:") + 1:]
    if len(tail) != len(labels):
        raise ValueError("incomplete ranking")
    ranked = []
    for index, line in enumerate(tail, 1):
        prefix = f"{index}. "
        if not line.startswith(prefix) or line[len(prefix):] not in labels:
            raise ValueError("invalid ranking label or position")
        ranked.append(line[len(prefix):])
    if len(set(ranked)) != len(labels) or parse_ranking_from_text(text) != ranked:
        raise ValueError("duplicate or ambiguous ranking")
    return text


def project_async_reviews(snapshot, receipts):
    """Reconcile the caller's cumulative receipt set without IO or mutation.

    Each receipt has exactly version, snapshot_sha256, event_id, reviewer_id
    and ranking. Late arrivals for this snapshot can fill missing reviewers;
    stale snapshots, malformed and unknown-reviewer rows are rejected. Exact
    event replay is idempotent; conflicting payloads for an event or multiple
    valid events for one reviewer are HOLD, never last-write-wins. A malformed
    peer bound to this snapshot cannot certify an otherwise valid same event.
    COMPLETE means only that the declared roster has structural reviews.
    No claim is made about actual sender identity, approval, timeliness,
    persistence, concurrent admission, or permission to send/use the reviews.
    """
    import re
    from collections import Counter, defaultdict

    responses = _checked_async_responses(snapshot)
    if type(receipts) not in (list, tuple):
        raise ValueError("expected receipt sequence")
    _, mapping = build_stage2_review_packet(snapshot.question, responses)
    fields = {"version", "snapshot_sha256", "event_id", "reviewer_id", "ranking"}
    rejected = Counter()
    events, bad_events = defaultdict(Counter), set()
    for receipt in receipts:
        if type(receipt) is not dict:
            rejected["MALFORMED"] += 1
            continue
        event, reviewer = receipt.get("event_id"), receipt.get("reviewer_id")
        digest = receipt.get("snapshot_sha256")
        current = (type(digest) is str and digest == snapshot.snapshot_sha256
                   and _async_id(event))
        if (set(receipt) != fields or type(receipt["version"]) is not int
                or receipt["version"] != ASYNC_REVIEW_VERSION
                or type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or not _async_id(event) or not _async_id(reviewer)):
            rejected["MALFORMED"] += 1
        elif digest != snapshot.snapshot_sha256:
            rejected["STALE_SNAPSHOT"] += 1
            continue
        elif reviewer not in snapshot.expected_reviewers:
            rejected["UNKNOWN_REVIEWER"] += 1
        else:
            try:
                ranking = _strict_async_ranking(receipt["ranking"], mapping)
            except ValueError:
                rejected["MALFORMED_RANKING"] += 1
            else:
                events[event][(reviewer, ranking)] += 1
                continue
        if current:
            bad_events.add(event)

    event_conflicts = {event for event, variants in events.items()
                       if len(variants) != 1 or event in bad_events}
    reviewer_events = defaultdict(set)
    duplicates = 0
    for event, variants in events.items():
        for (reviewer, _), count in variants.items():
            reviewer_events[reviewer].add(event)
            duplicates += count - 1
    reviewer_conflicts = {reviewer for reviewer, ids in reviewer_events.items()
                          if len(ids) != 1 or ids & event_conflicts}
    accepted = []
    for reviewer in snapshot.expected_reviewers:
        if reviewer in reviewer_conflicts or reviewer not in reviewer_events:
            continue
        event = next(iter(reviewer_events[reviewer]))
        _, ranking = next(iter(events[event]))
        accepted.append({"event_id": event, "model": reviewer, "ranking": ranking})
    pending = [x for x in snapshot.expected_reviewers
               if x not in {row["model"] for row in accepted}]
    status = "HOLD" if event_conflicts or reviewer_conflicts else "PENDING" if pending else "COMPLETE"
    return {"version": ASYNC_REVIEW_VERSION, "snapshot_sha256": snapshot.snapshot_sha256,
            "status": status, "reviews": accepted, "pending_reviewers": pending,
            "duplicate_replays": duplicates, "rejected": dict(sorted(rejected.items())),
            "conflicting_events": sorted(event_conflicts),
            "conflicting_reviewers": sorted(reviewer_conflicts),
            "aggregate_rankings": calculate_aggregate_rankings(accepted, mapping)
            if status == "COMPLETE" else [],
            "author_authenticated": False, "operational_authority": False}


def build_async_synthesis_messages(snapshot, receipts):
    """Prepare original chairman messages only for a complete projection.

    The caller still decides whether synthesis is authorized. These messages
    contain supplied model labels, reviewer IDs and text; they are not redacted.
    """
    projection = project_async_reviews(snapshot, receipts)
    if projection["status"] != "COMPLETE":
        raise ValueError("async review projection is not complete")
    return build_stage3_synthesis_messages(snapshot.question, _checked_async_responses(snapshot),
                                           projection["reviews"])
