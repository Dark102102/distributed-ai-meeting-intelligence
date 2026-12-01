from benchmarks.metrics import evaluate_extraction, match, similarity, word_errors


def test_word_error_rate_counts_substitutions_insertions_deletions():
    assert word_errors("the cat sat", "the cat sat") == (0, 3)
    assert word_errors("the cat sat", "the bat sat down") == (2, 3)
    assert word_errors("the cat sat", "cat") == (2, 3)


def test_paraphrased_tasks_match_but_unrelated_ones_do_not():
    assert similarity("Schedule a meeting with the support team", "Set up a short meeting with the support team") >= 0.5
    assert similarity("Write the release notes", "Fix the analytics tracking code") == 0.0
    matches = match(["Send notes to hiring manager", "Fix login", "Book a flight"],
                    ["Fix the login bug", "Send the interview notes"])
    assert [(p, e) for p, e, _ in matches] == [(1, 0), (0, 1)]  # one-to-one; "Book a flight" unmatched


def test_extraction_scoring():
    expected = {
        "actions": [{"description": "Finish the database migration", "owner": "Alex", "due_date_text": "Friday"},
                    {"description": "Write the release notes", "owner": "Sam", "due_date_text": None}],
        "not_actions": ["Move the search bar into the header"],
        "decisions": ["Release the beta on Wednesday"],
        "optional_decisions": [],
    }
    actions = [
        {"description": "Finish the database migration", "owner": "Alex", "due_date_text": "by Friday"},
        {"description": "Move the search bar to the header", "owner": None, "due_date_text": None},
    ]
    metrics = evaluate_extraction(actions, ["Release the mobile beta on Wednesday"], expected)
    assert metrics["action_precision"] == 0.5 and metrics["action_recall"] == 0.5
    assert metrics["suggestions_wrongly_extracted"] == 1
    assert metrics["owner_accuracy"] == 1.0 and metrics["due_text_accuracy"] == 1.0
    assert metrics["decision_recall"] == 1.0
