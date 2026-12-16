"""Unit tests for the weekly update of the boards."""

from datetime import UTC, datetime

import pandas as pd
import pytest
from evaluator import EvaluatorError
from weekly import (
    UPDATE_ZONE,
    day_label,
    last_update,
    names_this_week,
    next_update,
    shown_rows,
    update_label,
)


def _paris(*args) -> datetime:
    return datetime(*args, tzinfo=UPDATE_ZONE)


def _row(model: str, owner: str, submitted_at: str, is_baseline=False) -> dict:
    return {
        "model_name": model,
        "hf_username": owner,
        "submitted_at": submitted_at,
        "is_baseline": is_baseline,
    }


@pytest.mark.parametrize(
    ("now", "last", "following"),
    [
        (
            _paris(2026, 12, 16, 12, 0),
            _paris(2026, 12, 13, 23, 59),
            _paris(2026, 12, 20, 23, 59),
        ),
        (
            _paris(2026, 12, 20, 9, 0),
            _paris(2026, 12, 13, 23, 59),
            _paris(2026, 12, 20, 23, 59),
        ),
        (
            _paris(2026, 12, 20, 23, 58),
            _paris(2026, 12, 13, 23, 59),
            _paris(2026, 12, 20, 23, 59),
        ),
        (
            _paris(2026, 12, 20, 23, 59),
            _paris(2026, 12, 20, 23, 59),
            _paris(2026, 12, 27, 23, 59),
        ),
        (
            _paris(2026, 12, 21, 0, 1),
            _paris(2026, 12, 20, 23, 59),
            _paris(2026, 12, 27, 23, 59),
        ),
    ],
)
def test_the_boards_update_on_sunday_at_23_59_in_paris(now, last, following):
    assert last_update(now) == last
    assert next_update(now) == following


@pytest.mark.parametrize(
    ("now", "last", "following"),
    [
        (
            datetime(2026, 10, 24, 12, 0, tzinfo=UTC),
            datetime(2026, 10, 18, 21, 59, tzinfo=UTC),
            datetime(2026, 10, 25, 22, 59, tzinfo=UTC),
        ),
        (
            datetime(2027, 3, 27, 12, 0, tzinfo=UTC),
            datetime(2027, 3, 21, 22, 59, tzinfo=UTC),
            datetime(2027, 3, 28, 21, 59, tzinfo=UTC),
        ),
    ],
)
def test_an_update_follows_the_clock_change_in_paris(now, last, following):
    assert last_update(now) == last
    assert next_update(now) == following


def test_a_board_shows_only_the_rows_submitted_before_the_update():
    update = _paris(2026, 12, 20, 23, 59)
    rows = pd.DataFrame(
        [
            _row("before", "alice", "2026-12-20 22:58:59.999999"),
            _row("at", "alice", "2026-12-20 22:59:00.000000"),
            _row("after", "alice", "2026-12-21 08:00:00.000000"),
            _row("legacy", "alice", "2026-10-19 15:22:47"),
        ]
    )

    assert list(shown_rows(rows, update)["model_name"]) == ["before", "legacy"]


def test_a_board_compares_the_times_of_rows_in_iso_format():
    update = _paris(2026, 12, 20, 23, 59)
    rows = pd.DataFrame(
        [
            _row("before", "alice", "2026-12-20T10:00:00+00:00"),
            _row("after", "alice", "2026-12-20T23:00:00+00:00"),
        ]
    )

    assert list(shown_rows(rows, update)["model_name"]) == ["before"]


@pytest.mark.parametrize(
    "read",
    [
        lambda rows: shown_rows(rows, _paris(2026, 12, 20, 23, 59)),
        lambda rows: names_this_week(rows, "alice", _paris(2026, 12, 23, 12, 0)),
    ],
    ids=["board", "names"],
)
def test_a_row_without_a_date_raises(read):
    rows = pd.DataFrame(
        [
            _row("dated", "alice", "2026-12-21 08:00:00.000000"),
            _row("undated", "alice", None),
        ]
    )

    with pytest.raises(EvaluatorError, match="no valid submitted_at on 1 of 2 rows"):
        read(rows)


def test_the_names_of_the_week_skip_hvg_entries_baselines_and_other_accounts():
    rows = pd.DataFrame(
        [
            _row("last-week", "alice", "2026-12-20 22:58:00.000000"),
            _row("first", "alice", "2026-12-21 08:00:00.000000"),
            _row("first + HVG", "alice", "2026-12-21 08:00:00.000000"),
            _row("second", "alice", "2026-12-22 08:00:00.000000"),
            _row("first", "alice", "2026-12-22 09:00:00.000000"),
            _row("HVG-1200-genes", "alice", "2026-12-22 10:00:00.000000", True),
            _row("other", "bob", "2026-12-22 08:00:00.000000"),
        ]
    )

    names = names_this_week(rows, "alice", _paris(2026, 12, 23, 12, 0))

    assert names == ["first", "second"]


def test_an_update_reads_as_a_day_and_a_time_in_paris():
    update = datetime(2026, 12, 20, 22, 59, tzinfo=UTC)

    assert day_label(update) == "Sun 20 Dec"
    assert update_label(update) == "Sun 20 Dec, 23:59 (Paris time)"
