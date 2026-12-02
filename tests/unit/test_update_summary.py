"""Tests for the field-level model update summary."""

from gpustack_ctl.core.update_summary import (
    describe_update_changes,
    summarize_update_changes,
)


def test_scalar_change_is_reported():
    summary = summarize_update_changes(
        {"replicas": 1},
        {"replicas": 3},
        changed_fields=["replicas"],
    )
    entry = summary["fields"][0]
    assert entry["field"] == "replicas"
    assert entry["before"] == 1
    assert entry["after"] == 3
    assert entry["changed"] is True
    assert summary["changed_count"] == 1


def test_same_value_write_is_distinguished_from_a_change():
    summary = summarize_update_changes(
        {"replicas": 3},
        {"replicas": 3},
        changed_fields=["replicas"],
    )
    assert summary["fields"][0]["changed"] is False
    assert summary["changed_count"] == 0
    assert "already matched" in describe_update_changes(summary)


def test_replacement_list_reports_removed_entries():
    summary = summarize_update_changes(
        {"backend_parameters": ["--a=1", "--b=2", "--c=3"]},
        {"backend_parameters": ["--a=1", "--c=3"]},
        changed_fields=["backend_parameters"],
    )
    entry = summary["fields"][0]
    assert entry["removed"] == ["--b=2"]
    assert entry["added"] == []
    assert summary["removed_entry_count"] == 1


def test_env_mapping_reports_added_and_removed_keys():
    summary = summarize_update_changes(
        {"env": {"KEEP": "1", "DROP": "2"}},
        {"env": {"KEEP": "1", "NEW": "3"}},
        changed_fields=["env"],
    )
    entry = summary["fields"][0]
    assert entry["added"] == ["NEW"]
    assert entry["removed"] == ["DROP"]


def test_missing_field_is_not_treated_as_a_collection():
    summary = summarize_update_changes(
        {"description": None},
        {"description": "updated"},
        changed_fields=["description"],
    )
    entry = summary["fields"][0]
    assert "added" not in entry
    assert entry["changed"] is True


def test_summary_lists_every_requested_field():
    summary = summarize_update_changes(
        {"replicas": 1, "description": "old"},
        {"replicas": 2, "description": "old"},
        changed_fields=["replicas", "description"],
    )
    assert [entry["field"] for entry in summary["fields"]] == [
        "replicas",
        "description",
    ]
    assert summary["changed_count"] == 1


def test_description_names_changed_fields_and_removals():
    summary = summarize_update_changes(
        {"backend_parameters": ["--a=1", "--b=2"], "replicas": 1},
        {"backend_parameters": ["--a=1"], "replicas": 2},
        changed_fields=["backend_parameters", "replicas"],
    )
    text = describe_update_changes(summary)
    assert "backend_parameters" in text
    assert "replicas" in text
    assert "removed 1 collection entry" in text


def test_no_change_is_described_explicitly():
    summary = summarize_update_changes(
        {"replicas": 2},
        {"replicas": 2},
        changed_fields=["replicas"],
    )
    assert describe_update_changes(summary).startswith("no field value changed")
