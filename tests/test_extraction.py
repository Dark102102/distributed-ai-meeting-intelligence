import json
from datetime import date

import pytest

from meetflow.errors import MalformedModelOutput
from meetflow.extraction import parse_model_output, postprocess, resolve_due_date
from meetflow.inference.base import Segment
from meetflow.inference.rules import extract_with_rules

SEGMENTS = [
    Segment(82.4, 88.0, "Alex, please finish the database migration by Friday."),
    Segment(91.2, 95.0, "Sarah will review the API documentation."),
    Segment(96.0, 100.0, "We decided to ship the beta next week."),
]


def _process(payload, meeting_date=None):
    return postprocess(parse_model_output(json.dumps(payload)), SEGMENTS, meeting_date=meeting_date)


def test_rule_extractor_reproduces_the_proposal_example():
    actions, decisions = _process(extract_with_rules(SEGMENTS))
    assert [(a.description, a.owner, a.due_date_text, a.due_date, a.source_start_seconds) for a in actions] == [
        ("Finish the database migration", "Alex", "Friday", None, 82.4),
        ("Review the API documentation", "Sarah", None, None, 91.2),
    ]
    assert "due_date_unresolved" in actions[0].flags
    assert "missing_due_date" in actions[1].flags
    assert [d.description for d in decisions] == ["Ship the beta next week"]


def test_relative_dates_resolve_only_when_unambiguous():
    monday = date(2026, 11, 23)
    assert resolve_due_date("Friday", None) is None
    assert resolve_due_date("Friday", monday) == date(2026, 11, 27)
    assert resolve_due_date("Monday", monday) is None  # today or next week?
    assert resolve_due_date("tomorrow", monday) == date(2026, 11, 24)
    assert resolve_due_date("December 4", monday) == date(2026, 12, 4)
    assert resolve_due_date("2026-12-04", monday) == date(2026, 12, 4)
    assert resolve_due_date("next sprint", monday) is None


def test_owner_who_never_appears_in_the_transcript_is_removed():
    actions, _ = _process({"actions": [{"description": "Finish the database migration", "owner": "Jordan",
                                        "source_start_seconds": 82.4}]})
    assert actions[0].owner is None
    assert {"owner_not_in_transcript", "missing_owner"} <= set(actions[0].flags)


def test_placeholder_owner_becomes_unknown():
    actions, _ = _process({"actions": [{"description": "Review the API documentation", "owner": "the team",
                                        "source_start_seconds": 91.2}]})
    assert actions[0].owner is None and "owner_unclear" in actions[0].flags


def test_items_not_said_in_the_meeting_are_dropped():
    """E.g. a model copying its prompt example, or inventing a task."""
    report = {}
    actions, decisions = postprocess(parse_model_output(json.dumps({
        "actions": [{"description": "Order the extra flour", "owner": "Alex", "source_start_seconds": 82.4},
                    {"description": "Finish the database migration", "source_start_seconds": 82.4}],
        "decisions": [{"description": "Keep the same holiday menu", "source_start_seconds": 96.0}],
    })), SEGMENTS, report=report)
    assert [a.description for a in actions] == ["Finish the database migration"]
    assert decisions == [] and report["ungrounded_items"] == 2


def test_same_task_for_two_people_stays_separate_but_recap_duplicates_merge():
    segments = [Segment(10.0, 15.0, "Lena and Marcus, please each write a job description by December 10."),
                Segment(60.0, 70.0, "To recap, Lena and Marcus write job descriptions.")]
    actions, _ = postprocess(parse_model_output(json.dumps({"actions": [
        {"description": "Write a job description", "owner": "Lena", "due_date_text": "December 10", "source_start_seconds": 10},
        {"description": "Write a job description", "owner": "Marcus", "due_date_text": "December 10", "source_start_seconds": 10},
        {"description": "Write a job description", "owner": "Lena", "source_start_seconds": 60},
    ]})), segments)
    assert [(a.owner, a.due_date_text) for a in actions] == [("Lena", "December 10"), ("Marcus", "December 10")]
    assert "merged_duplicate" in actions[0].flags


def test_request_and_acceptance_of_the_same_task_are_merged():
    segments = [Segment(140.0, 143.0, "Zoe, can you let the sales team know about the change before the weekend?"),
                Segment(143.0, 147.0, "Yes, I will send an email to the sales team on Thursday."),
                Segment(150.0, 155.0, "Zoe, please also publish the help article by Friday.")]
    actions, _ = postprocess(parse_model_output(json.dumps({"actions": [
        {"description": "Let the sales team know about the change", "owner": "Zoe", "source_start_seconds": 140},
        {"description": "Send an email to the sales team on Thursday", "owner": "Zoe", "source_start_seconds": 143},
        {"description": "Publish the help article", "owner": "Zoe", "due_date_text": "Friday", "source_start_seconds": 150},
    ]})), segments)
    assert [(a.description, a.due_date_text) for a in actions] == [
        ("Let the sales team know about the change", "Thursday"),  # deadline taken from the acceptance
        ("Publish the help article", "Friday"),  # same owner, different task: kept
    ]


def test_deadline_left_in_the_description_is_moved_to_the_deadline_field():
    actions, _ = _process({"actions": [{"description": "Finish the database migration by Friday",
                                        "owner": "Alex", "source_start_seconds": 82.4}]})
    assert (actions[0].description, actions[0].due_date_text) == ("Finish the database migration", "Friday")


def test_only_date_like_phrases_are_moved_out_of_descriptions():
    segments = [Segment(10.0, 15.0, "Marcus, can you summarize where things stand on onboarding?")]
    actions, _ = postprocess(parse_model_output(json.dumps({"actions": [
        {"description": "Summarize where things stand on onboarding", "owner": "Marcus", "source_start_seconds": 10},
    ]})), segments)
    assert (actions[0].description, actions[0].due_date_text) == ("Summarize where things stand on onboarding", None)


def test_restated_decisions_are_kept_once_and_are_not_tasks():
    segments = [Segment(170.0, 176.0, "Should we add a self service password reset page? It might cut the backlog."),
                Segment(176.0, 180.0, "We agreed to build a self service password reset page this quarter."),
                Segment(230.0, 236.0, "We decided to hire one data engineer and one front end engineer.")]
    report = {}
    actions, decisions = postprocess(parse_model_output(json.dumps({
        "actions": [{"description": "Hire one data engineer and one front end engineer", "owner": None,
                     "source_start_seconds": 230}],
        "decisions": [
            {"description": "Add a self-service password reset page", "source_start_seconds": 170},
            {"description": "Agreed to build a self service password reset page this quarter", "source_start_seconds": 176},
            {"description": "We decided to hire one data engineer and one front end engineer", "source_start_seconds": 230},
        ]})), segments, report=report)
    assert [d.description for d in decisions] == [
        "Add a self-service password reset page", "Hire one data engineer and one front end engineer"]
    assert actions == [] and report["actions_restating_decisions"] == 1


def test_owner_name_and_deadline_are_trimmed_from_descriptions():
    actions, _ = _process({"actions": [{"description": "Alex finish the database migration by Friday.",
                                        "owner": "Alex", "due_date_text": "Friday", "source_start_seconds": 82.4}]})
    assert actions[0].description == "Finish the database migration"


def test_due_date_not_said_in_the_meeting_is_removed():
    actions, _ = _process({"actions": [{"description": "Review the API documentation", "owner": "Sarah",
                                        "due_date_text": "Tuesday", "source_start_seconds": 91.2}]})
    assert actions[0].due_date_text is None and "due_date_not_in_transcript" in actions[0].flags


def test_duplicate_actions_are_merged():
    actions, _ = _process({"actions": [
        {"description": "finish the database migration.", "source_start_seconds": 82.4},
        {"description": "Finish the database migration", "owner": "Alex", "source_start_seconds": 85.0},
    ]})
    assert len(actions) == 1
    assert actions[0].owner == "Alex" and "merged_duplicate" in actions[0].flags


def test_invented_timestamp_snaps_to_real_transcript():
    actions, _ = _process({"actions": [{"description": "Ship it", "source_start_seconds": 500}]})
    assert actions[0].source_start_seconds == 96.0 and "timestamp_adjusted" in actions[0].flags


def test_json_inside_prose_and_code_fence_with_one_bad_item():
    raw = ('Here you go:\n```json\n{"actions": [{"description": "Finish the migration", '
           '"source_start_seconds": 82.4}, {"owner": "Bob"}], "decisions": []}\n```')
    parsed = parse_model_output(raw)
    assert len(parsed.actions) == 1 and parsed.dropped == 1


@pytest.mark.parametrize("raw", [
    "",
    "Sure! Here are the tasks.",
    "{not json}",
    "[1, 2, 3]",
    '{"actions": "none"}',
    '{"actions": [{"owner": "Alex"}]}',
])
def test_malformed_model_output_is_rejected(raw):
    with pytest.raises(MalformedModelOutput):
        parse_model_output(raw)
