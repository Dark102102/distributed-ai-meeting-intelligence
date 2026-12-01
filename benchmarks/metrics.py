"""Quality metrics: word error rate and action/decision precision and recall."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from meetflow.textutil import normalize_text

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "and", "on", "in", "with", "by", "at", "from", "about",
    "their", "our", "my", "your", "his", "her", "its", "it", "this", "that", "these", "those",
    "be", "is", "are", "will", "please", "s", "me", "us", "them", "new",
}


def word_errors(reference: str, hypothesis: str, normalize: Callable[[str], str] = normalize_text) -> tuple[int, int]:
    """Return (substitutions + deletions + insertions, number of reference words)."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_word != hyp_word))
        previous = current
    return previous[-1], len(ref)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_tokens(text: str) -> set[str]:
    return {_stem(w) for w in normalize_text(text).split() if w not in STOPWORDS}


def similarity(a: str, b: str) -> float:
    """Overlap coefficient of content words (lenient to short paraphrases)."""
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    shared = len(ta & tb)
    if shared < min(2, len(ta), len(tb)):
        return 0.0
    return shared / min(len(ta), len(tb))


def match(predicted: Sequence[str], expected: Sequence[str], threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by similarity."""
    pairs = sorted(
        ((similarity(p, e), i, j) for i, p in enumerate(predicted) for j, e in enumerate(expected)),
        reverse=True,
    )
    used_p, used_e, matches = set(), set(), []
    for score, i, j in pairs:
        if score < threshold:
            break
        if i not in used_p and j not in used_e:
            used_p.add(i)
            used_e.add(j)
            matches.append((i, j, score))
    return matches


def _same_name(a: str | None, b: str | None) -> bool:
    return normalize_text(a or "") == normalize_text(b or "")


def _same_due(predicted: str | None, expected: str | None) -> bool:
    strip = lambda t: " ".join(w for w in normalize_text(t or "").split() if w not in {"by", "the", "on", "before"})  # noqa: E731
    p, e = strip(predicted), strip(expected)
    return p == e or (bool(p) and bool(e) and (p in e or e in p))


def evaluate_extraction(actions: Sequence[dict], decisions: Sequence[str], expected: dict) -> dict:
    exp_actions = expected["actions"]
    pred_desc = [a["description"] for a in actions]
    action_matches = match(pred_desc, [a["description"] for a in exp_actions])
    matched_pred = {i for i, _, _ in action_matches}
    suggestion_hits = [i for i, _, _ in match([pred_desc[i] for i in range(len(pred_desc)) if i not in matched_pred],
                                              expected.get("not_actions", []))]

    owner_ok = sum(_same_name(actions[i].get("owner"), exp_actions[j]["owner"]) for i, j, _ in action_matches)
    due_ok = sum(_same_due(actions[i].get("due_date_text"), exp_actions[j]["due_date_text"]) for i, j, _ in action_matches)

    optional = expected.get("optional_decisions", [])
    optional_hits = {i for i, _, _ in match(decisions, optional)}
    scored_decisions = [d for i, d in enumerate(decisions) if i not in optional_hits]
    decision_matches = match(scored_decisions, expected["decisions"])

    tp = len(action_matches)
    return {
        "actions_predicted": len(actions),
        "actions_expected": len(exp_actions),
        "actions_matched": tp,
        "action_precision": tp / len(actions) if actions else (1.0 if not exp_actions else 0.0),
        "action_recall": tp / len(exp_actions) if exp_actions else 1.0,
        "suggestions_wrongly_extracted": len(suggestion_hits),
        "owner_accuracy": owner_ok / tp if tp else None,
        "due_text_accuracy": due_ok / tp if tp else None,
        "decisions_predicted": len(scored_decisions),
        "decision_precision": len(decision_matches) / len(scored_decisions) if scored_decisions else (
            1.0 if not expected["decisions"] else 0.0),
        "decision_recall": len(decision_matches) / len(expected["decisions"]) if expected["decisions"] else 1.0,
    }
