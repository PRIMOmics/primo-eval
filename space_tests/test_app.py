"""Unit tests for submission feedback in the PRIMO app."""

import ast
import asyncio
import importlib
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
from boards import ALL, build_boards
from scoring import TaskScore
from versions import CURRENT

from .conftest import CLOSED, METHOD, REGISTRY

previous_gradio = sys.modules.get("gradio")
gradio_stub = ModuleType("gradio")
gradio_stub.themes = SimpleNamespace(
    Base=lambda **kwargs: SimpleNamespace(set=lambda **values: {**kwargs, **values}),
    LocalFont=lambda name, weights: (name, weights),
)
gradio_stub.OAuthProfile = object
gradio_stub.Request = object
gradio_stub.Blocks = object
gradio_stub.Tabs = lambda selected: selected
gradio_stub.Radio = lambda **kwargs: kwargs
gradio_stub.skip = lambda: "skip"
sys.modules["gradio"] = gradio_stub
app = importlib.import_module("app")
if previous_gradio is None:
    sys.modules.pop("gradio")
else:
    sys.modules["gradio"] = previous_gradio


UPDATE = datetime(2026, 12, 20, 22, 59, tzinfo=UTC)


def _freeze(monkeypatch, moment: datetime) -> None:
    """Set the clock of the Space to ``moment``."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz)

    monkeypatch.setattr(app, "datetime", Clock)


def _ledger(*rows) -> pd.DataFrame:
    """A ``task_results.csv`` frame of ``(model_name, hf_username, task_id)`` rows."""
    return pd.DataFrame(
        [
            {
                "model_name": model,
                "hf_username": owner,
                "task_id": task_id,
                "score": 0.5,
                "submitted_at": "2026-01-01",
                "is_baseline": False,
            }
            for model, owner, task_id in rows
        ],
        columns=[
            "model_name",
            "hf_username",
            "task_id",
            "score",
            "submitted_at",
            "is_baseline",
        ],
    )


def _result() -> dict:
    return {
        "n_datasets_scored": 1,
        "n_datasets_total": 1,
        "categories": {"clinical_scores": {"metric": "pearson", "mean": 0.75}},
        "full_coverage": True,
        "missing": [],
        "incomplete": [],
        "per_task": [
            SimpleNamespace(
                task_id="t901", score=0.75, repeat_scores=[], diagnostics={}
            )
        ],
    }


def _evaluate(
    monkeypatch,
    append_results,
    result=None,
    published=None,
    model="eva-rna-v1",
    hvg_fails=False,
    public_task_ids=lambda token, revision: set(),
) -> str:
    def score_all(path, token, modality, representation, reference=None):
        if reference is not None and hvg_fails:
            raise RuntimeError("reference unavailable")
        return result or _result()

    monkeypatch.setattr(app, "_claimed_by", lambda df, model: "")
    monkeypatch.setattr(
        app, "_results_frame", lambda: published if published is not None else _ledger()
    )
    monkeypatch.setattr(app, "score_all", score_all)
    monkeypatch.setattr(app, "fetch_public_task_ids", public_task_ids)
    monkeypatch.setattr(app, "fetch_hvg_reference", lambda token: "hvg.parquet")
    monkeypatch.setattr(app, "append_results", append_results)
    monkeypatch.setattr(app, "archive_submission", lambda *args: {})
    monkeypatch.setattr(app, "append_submission", lambda meta, token: None)

    return app.evaluate(
        "submission.csv",
        "bulk-rna",
        model,
        "Scienta",
        True,
        "person@example.org",
        "",
        "",
        METHOD,
        SimpleNamespace(username="submitter"),
    )


def test_a_saved_submission_gives_no_private_score_but_the_next_update(monkeypatch):
    _freeze(monkeypatch, datetime(2026, 12, 23, 11, 0, tzinfo=UTC))

    summary = _evaluate(monkeypatch, lambda rows, token: None)

    assert "**eva-rna-v1** is saved" in summary
    assert "after the next update, on Sun 27 Dec, 23:59 (Paris time)" in summary
    assert "Model names used this week: 1 of 4." in summary
    assert "covered 1/1 datasets" in summary
    assert "clinical_scores" not in summary
    assert "0.75" not in summary


def test_the_reply_gives_the_scores_of_the_public_tasks_only(monkeypatch):
    per_task = [
        TaskScore("t901", "d901", "clinical_scores", "pearson", 0.75, 30),
        TaskScore("t902", "d901", "endotype", "auroc", 0.91, 30),
    ]

    summary = _evaluate(
        monkeypatch,
        lambda rows, token: None,
        result={**_result(), "per_task": per_task},
        public_task_ids=lambda token, revision: {"t901"},
    )

    assert "**Scores on the public tasks**" in summary
    assert "- **clinical_scores** (pearson) = 0.750" in summary
    assert "endotype" not in summary
    assert "0.910" not in summary


def test_the_submission_is_saved_when_the_public_tasks_cannot_be_listed(
    monkeypatch,
):
    persisted = []

    summary = _evaluate(
        monkeypatch,
        lambda rows, token: persisted.extend(rows),
        public_task_ids=_unreachable,
    )

    assert {row["model_name"] for row in persisted} == {
        "eva-rna-v1",
        "eva-rna-v1 + HVG",
    }
    assert "public tasks could not be shown (our side)" in summary
    assert "**eva-rna-v1** is saved" in summary


def test_table_sort_prefers_the_numeric_cell_value_over_sd_display_text():
    assert "cell.dataset.sortValue || cell.textContent.trim()" in app.TABLE_SORT_JS


def test_table_sort_reads_numbers_with_a_thousands_separator():
    assert 'Number(text.replaceAll(",", ""))' in app.TABLE_SORT_JS


def test_a_column_sort_marks_the_table_so_the_top_three_frame_hides():
    assert "table.dataset.sorted" in app.TABLE_SORT_JS


def test_the_cite_button_opens_its_window():
    assert 'querySelector("#pm-cite-dialog")?.showModal()' in app.TABLE_SORT_JS


def test_the_find_box_hides_the_score_columns_of_other_models():
    assert 'event.target.closest(".pm-find")' in app.TABLE_SORT_JS
    assert 'table.querySelectorAll("th[data-score]")' in app.TABLE_SORT_JS


def test_a_top_bar_link_switches_the_page_without_a_reload():
    assert '#pm-pages button[role="tab"]' in app.TABLE_SORT_JS
    assert "window.history.pushState" in app.TABLE_SORT_JS
    assert '"popstate"' in app.TABLE_SORT_JS


def test_a_link_to_another_board_version_still_reloads():
    assert (
        'target.searchParams.get("version") !== url.searchParams.get("version")'
        in app.TABLE_SORT_JS
    )


def test_owned_model_name_does_not_reveal_owner(monkeypatch):
    monkeypatch.setattr(app, "_results_frame", lambda: _ledger())
    monkeypatch.setattr(app, "_claimed_by", lambda df, model: "private-owner")

    summary = app.evaluate(
        "submission.csv",
        "bulk-rna",
        "eva-rna-v1",
        "Scienta",
        True,
        "person@example.org",
        "",
        "",
        METHOD,
        SimpleNamespace(username="submitter"),
    )

    assert summary == (
        "The model name `eva-rna-v1` is already submitted by another HF account. "
        "Resubmission of the same model is allowed only from the same HF account. "
        "Please pick another name."
    )
    assert "private-owner" not in summary


def test_failed_leaderboard_save_does_not_claim_model_is_visible(monkeypatch):
    def fail(rows, token):
        raise RuntimeError("Hub unavailable")

    summary = _evaluate(monkeypatch, fail)

    assert "is saved" not in summary
    assert "leaderboard was not saved" in summary


def test_submission_without_valid_scores_is_not_claimed_or_persisted(monkeypatch):
    persisted = []
    result = _result()
    result["per_task"] = []

    summary = _evaluate(
        monkeypatch,
        lambda rows, token: persisted.extend(rows),
        result,
    )

    assert persisted == []
    assert "is saved" not in summary
    assert "No valid scores were produced" in summary


def test_registry_flags_the_public_tasks(monkeypatch):
    monkeypatch.delenv("PRIMO_FIXTURE", raising=False)
    monkeypatch.setattr(app, "fetch_manifest", lambda token, revision: [{"id": "d901"}])
    monkeypatch.setattr(
        app,
        "fetch_tasks_registry",
        lambda token, revision: [
            {"task_id": "t901", "dataset_id": "d901"},
            {"task_id": "t902", "dataset_id": "d901"},
        ],
    )
    monkeypatch.setattr(app, "fetch_public_task_ids", lambda token, revision: {"t902"})
    registry = app._registry_by_id(CURRENT)
    assert registry["t901"]["public"] is False
    assert registry["t902"]["public"] is True


def _init(monkeypatch, registry, boards, **query):
    empty = pd.DataFrame(columns=app.RESULT_COLUMNS)
    monkeypatch.setattr(
        app,
        "_page_state",
        lambda version, revision=None: (registry, boards, empty, version),
    )
    monkeypatch.setattr(app, "results_hash", lambda token: ("hash-1", "commit-1"))
    monkeypatch.setattr(app, "PAGES_BY_VERSION", {})
    monkeypatch.setattr(app, "_render_every_view", lambda pages: None)
    monkeypatch.setattr(app.gr, "Tabs", lambda **kwargs: kwargs, raising=False)
    return app._init(SimpleNamespace(query_params=query))


def test_every_page_lands_on_its_tab_and_renders_the_view(
    monkeypatch, registry, boards
):
    on_tasks = _init(monkeypatch, registry, boards, tab="tasks")
    on_boards = _init(monkeypatch, registry, boards, tab="boards")

    assert on_tasks[0] == {"selected": "tasks"}
    assert on_boards[0] == {"selected": "leaderboard"}
    assert "<b>5</b> tasks" in on_tasks[3]


def test_a_view_link_sets_its_pills(monkeypatch, registry, boards):
    pills = _init(
        monkeypatch, registry, boards, area="gastroenterology", task="clinical-scores"
    )[4:7]

    assert [pill["value"] for pill in pills] == [
        "bulk-rna",
        "gastroenterology",
        "clinical-scores",
    ]


def test_an_old_board_link_opens_its_view(monkeypatch, registry, boards):
    pills = _init(monkeypatch, registry, boards, board="endotype-bulk-rna")[4:7]

    assert [pill["value"] for pill in pills] == ["bulk-rna", ALL, "endotype"]


def test_an_unknown_pill_falls_back_to_all(monkeypatch, registry, boards):
    pills = _init(monkeypatch, registry, boards, area="nowhere", task="nothing")[4:7]

    assert [pill["value"] for pill in pills] == ["bulk-rna", ALL, ALL]


def test_the_hvg_pill_opens_on_best_unless_the_link_asks(monkeypatch, registry, boards):
    pills = [
        _init(monkeypatch, registry, boards, **query)[7]["value"]
        for query in ({}, {"hvg": "show"}, {"hvg": "hide"}, {"hvg": "other"})
    ]

    assert pills == ["best", "show", "hide", "best"]
    assert 'hvg: "best"' in app.VIEW_URL_JS


def test_hovering_best_says_which_row_each_model_keeps():
    assert '#pm-hvg [data-testid="Best-radio-label"]' in app.TABLE_SORT_JS
    assert "whichever has the higher Elo on this view." in app.TABLE_SORT_JS
    _check_the_space_build(
        "pill = next(b for b in demo.blocks.values() "
        "if getattr(b, 'elem_id', None) == 'pm-hvg'); "
        "assert ('Best', 'best') in pill.choices, pill.choices"
    )


def test_a_session_without_pages_asks_for_a_reload():
    click = app._on_pill(None, None, "bulk-rna", "dermatology", ALL, "hide", "show")

    assert click == (
        "skip",
        "skip",
        '<span hidden data-view="bulk-rna|dermatology|all|hide|show"></span>'
        + app.RELOAD_NOTE,
        "skip",
    )


def _counted_builds(monkeypatch, registry: dict) -> list:
    """Record each build of the pages, from ``registry`` and no results."""
    builds = []
    empty = pd.DataFrame(columns=app.RESULT_COLUMNS)

    def page_state(version, revision=None):
        builds.append(version)
        return registry, build_boards(registry), empty, version

    monkeypatch.setattr(app, "_page_state", page_state)
    monkeypatch.setattr(app, "PAGES_BY_VERSION", {})
    return builds


def _unreachable(*args):
    raise ConnectionError("Hub unavailable")


def test_the_pages_are_built_again_only_when_the_results_file_changes(monkeypatch):
    builds = _counted_builds(monkeypatch, dict(REGISTRY))
    hashes = iter([("a", "commit-a"), ("a", "commit-a"), ("b", "commit-b")])
    monkeypatch.setattr(app, "results_hash", lambda token: next(hashes))

    first, second, third = [app._pages(CURRENT) for _ in range(3)]

    assert second is first
    assert third is not first
    assert len(builds) == 2


def test_the_pages_are_built_again_when_a_weekly_update_passes(monkeypatch):
    builds = _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    _freeze(monkeypatch, datetime(2026, 12, 20, 22, 58, tzinfo=UTC))
    before = app._pages(CURRENT)
    _freeze(monkeypatch, UPDATE)
    after = app._pages(CURRENT)

    assert after is not before
    assert after.update == UPDATE
    assert len(builds) == 2


def test_each_version_keeps_its_own_pages(monkeypatch):
    builds = _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))

    current, closed = app._pages(CURRENT), app._pages(CLOSED)

    assert current.state[3] == CURRENT
    assert closed.state[3] == CLOSED
    assert app._pages(CURRENT) is current
    assert len(builds) == 2


def test_pages_without_a_registry_are_not_kept(monkeypatch):
    builds = _counted_builds(monkeypatch, {})
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))

    app._pages(CURRENT)
    app._pages(CURRENT)

    assert len(builds) == 2


def test_the_last_pages_show_when_the_hub_gives_no_hash(monkeypatch):
    builds = _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    kept = app._pages(CURRENT)
    monkeypatch.setattr(app, "results_hash", _unreachable)

    assert app._pages(CURRENT) is kept
    assert len(builds) == 1


def test_the_last_pages_show_when_a_new_build_fails(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    kept = app._pages(CURRENT)
    builds = _counted_builds(monkeypatch, {})
    app.PAGES_BY_VERSION[CURRENT.number] = kept
    monkeypatch.setattr(app, "results_hash", lambda token: ("b", "commit-b"))

    assert app._pages(CURRENT) is kept
    assert app._pages(CURRENT) is kept
    assert len(builds) == 2


def test_pages_built_without_a_hash_are_not_kept(monkeypatch):
    builds = _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", _unreachable)

    app._pages(CURRENT)
    app._pages(CURRENT)

    assert len(builds) == 2
    assert app.PAGES_BY_VERSION == {}


def _fake_hub(monkeypatch) -> None:
    """Serve the test registry and no results from the Hub, at hash ``a``."""
    monkeypatch.delenv("PRIMO_FIXTURE", raising=False)
    tasks = list(REGISTRY.values())
    datasets = [{"id": task["dataset_id"]} for task in tasks]
    monkeypatch.setattr(app, "fetch_manifest", lambda token, revision: datasets)
    monkeypatch.setattr(app, "fetch_tasks_registry", lambda token, revision: tasks)
    monkeypatch.setattr(app, "fetch_public_task_ids", lambda token, revision: set())
    monkeypatch.setattr(
        app,
        "read_results",
        lambda token, revision: pd.DataFrame(columns=app.RESULT_COLUMNS),
    )
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    monkeypatch.setattr(app, "PAGES_BY_VERSION", {})


def test_the_results_are_read_at_the_commit_of_their_hash(monkeypatch):
    _fake_hub(monkeypatch)
    revisions = []
    empty = pd.DataFrame(columns=app.RESULT_COLUMNS)
    monkeypatch.setattr(
        app, "read_results", lambda token, revision: revisions.append(revision) or empty
    )

    app._pages(CURRENT)

    assert revisions == ["commit-a"]


@pytest.mark.parametrize("fetch", ["read_results", "fetch_public_task_ids"])
def test_pages_built_from_a_failed_fetch_are_not_kept(monkeypatch, fetch):
    _fake_hub(monkeypatch)
    kept = app._pages(CURRENT)
    monkeypatch.setattr(app, fetch, _unreachable)
    monkeypatch.setattr(app, "results_hash", lambda token: ("b", "commit-b"))

    assert app._pages(CURRENT) is kept
    assert app.PAGES_BY_VERSION == {CURRENT.number: kept}


def test_a_view_is_rendered_once_per_results_file(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    rendered = []
    monkeypatch.setattr(
        app, "render_view", lambda *args: rendered.append(args) or "view"
    )
    pages = app._pages(CURRENT)

    for hvg in ("show", "show", "hide"):
        html = app._view_html(pages, "bulk-rna", ALL, ALL, hvg, "show")
        assert html.endswith("view")

    assert len(rendered) == 2


def test_a_view_starts_with_a_marker_of_its_pills(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    monkeypatch.setattr(app, "render_view", lambda *args: "view")
    pages = app._pages(CURRENT)

    html = app._view_html(pages, "bulk-rna", ALL, ALL, "hide", "show")

    assert html == '<span hidden data-view="bulk-rna|all|all|hide|show"></span>view'


def _rendered_models(monkeypatch, scores: dict[str, tuple], views) -> list[set]:
    """The models each of ``views`` renders, from one score per registry task."""
    registry = dict(REGISTRY)
    df = pd.DataFrame(
        [
            {
                "model_name": model,
                "task_id": task_id,
                "score": score,
                "submitted_at": "2026-01-01",
                "is_baseline": False,
            }
            for model, task_scores in scores.items()
            for task_id, score in zip(registry, task_scores)
        ]
    )
    pages = app._built_pages(
        (registry, build_boards(registry), df, CURRENT), "a", UPDATE
    )
    rows = []
    monkeypatch.setattr(
        app,
        "render_view",
        lambda board, df, by_id, name: rows.append(set(df["model_name"])) or "view",
    )
    for view in views:
        app._view_html(pages, *view)
    return rows


def _dated_rows(registry: dict, dates: dict[str, str]) -> pd.DataFrame:
    """One score per registry task for each model, submitted at its date."""
    return pd.DataFrame(
        [
            {
                "model_name": model,
                "task_id": task_id,
                "score": 0.5,
                "submitted_at": submitted_at,
                "is_baseline": False,
            }
            for model, submitted_at in dates.items()
            for task_id in registry
        ]
    )


@pytest.mark.parametrize("version", [CURRENT, CLOSED], ids=["current", "closed"])
def test_a_view_hides_the_entries_submitted_after_the_last_update(monkeypatch, version):
    registry = dict(REGISTRY)
    df = _dated_rows(
        registry,
        {"shown": "2026-12-20 22:58:00.000000", "hidden": "2026-12-20 22:59:00.000000"},
    )
    pages = app._built_pages(
        (registry, build_boards(registry), df, version), "a", UPDATE
    )
    rows = []
    monkeypatch.setattr(
        app,
        "render_view",
        lambda board, df, by_id, name: rows.append(set(df["model_name"])) or "view",
    )

    app._view_html(pages, "bulk-rna", ALL, ALL, "show", "show")

    assert rows == [{"shown"}]
    assert "<li><b>1</b> models</li>" in pages.hero


def test_only_the_current_version_gives_the_next_update():
    registry = dict(REGISTRY)
    df = _dated_rows(registry, {"eva": "2026-01-01"})
    boards = build_boards(registry)

    current = app._built_pages((registry, boards, df, CURRENT), "a", UPDATE)
    closed = app._built_pages((registry, boards, df, CLOSED), "a", UPDATE)

    assert "next update Sun 27 Dec, 23:59 (Paris time)" in current.hero
    assert "next update" not in closed.hero
    assert "Updated 2026-01-01" in closed.hero


def _serve(monkeypatch, registry: dict, hub: SimpleNamespace) -> None:
    """A Hub that serves ``hub.rows`` under the hash ``hub.hash``, no pages kept."""
    monkeypatch.setattr(app, "results_hash", lambda token: (hub.hash, "commit"))
    monkeypatch.setattr(
        app,
        "_page_state",
        lambda version, revision=None: (
            registry,
            build_boards(registry),
            hub.rows,
            version,
        ),
    )
    monkeypatch.setattr(app, "PAGES_BY_VERSION", {})
    monkeypatch.setattr(app, "_render_every_view", lambda pages: None)
    monkeypatch.setattr(app.gr, "Tabs", lambda **kwargs: kwargs, raising=False)


def _nav() -> str:
    """The top bar that a page load gets."""
    return app._init(SimpleNamespace(query_params={}))[1]


def test_a_row_without_a_date_keeps_the_last_pages_under_a_notice(monkeypatch):
    registry = dict(REGISTRY)
    good = _dated_rows(registry, {"eva": "2026-12-01 10:00:00.000000"})
    hub = SimpleNamespace(hash="a", rows=good)
    _serve(monkeypatch, registry, hub)
    kept = app._pages(CURRENT)

    hub.hash, hub.rows = "b", good.assign(submitted_at=None)

    assert app._pages(CURRENT) is kept
    assert app.STALE_NOTICE in _nav()


def test_the_notice_leaves_once_the_dates_are_fixed(monkeypatch):
    registry = dict(REGISTRY)
    good = _dated_rows(registry, {"eva": "2026-12-01 10:00:00.000000"})
    hub = SimpleNamespace(hash="a", rows=good)
    _serve(monkeypatch, registry, hub)
    kept = app._pages(CURRENT)
    hub.hash, hub.rows = "b", good.assign(submitted_at=None)
    app._pages(CURRENT)

    hub.hash, hub.rows = "a", good

    assert app._pages(CURRENT) is kept
    assert app.STALE_NOTICE not in _nav()


def test_a_row_without_a_date_and_no_pages_kept_shows_the_notice(monkeypatch):
    registry = dict(REGISTRY)
    hub = SimpleNamespace(hash="b", rows=_dated_rows(registry, {"eva": None}))
    _serve(monkeypatch, registry, hub)

    pages = app._pages(CURRENT)

    assert pages.stale
    assert pages.state[0] == {}
    assert app.PAGES_BY_VERSION == {}
    assert app.STALE_NOTICE in _nav()


def test_the_hvg_pill_sets_the_rows_of_the_view(monkeypatch):
    scores = {"eva": (0.5,) * 5, "eva + HVG": (0.9,) * 5, "foo": (0.7,) * 5}
    views = [("bulk-rna", ALL, ALL, hvg, "show") for hvg in ("show", "best", "hide")]

    rows = _rendered_models(monkeypatch, scores, views)

    assert rows == [{"eva", "eva + HVG", "foo"}, {"eva + HVG", "foo"}, {"eva", "foo"}]


def test_best_chooses_on_the_tasks_the_view_shows(monkeypatch):
    """``t904`` is public: hiding it turns a tie into a win of the ``+ HVG`` row."""
    scores = {"eva": (0.4, 0.4, 0.9, 0.9, 0.5), "eva + HVG": (0.9, 0.9, 0.4, 0.4, 0.5)}
    views = [("bulk-rna", ALL, ALL, "best", public) for public in ("show", "hide")]

    rows = _rendered_models(monkeypatch, scores, views)

    assert rows == [{"eva"}, {"eva + HVG"}]


def test_every_view_keeps_the_variant_picked_on_the_public_tasks(monkeypatch, family):
    """``fam-b`` wins the public ``t904`` and loses every other task."""
    scores = {"fam-a": (0.9, 0.9, 0.9, 0.1, 0.9), "fam-b": (0.1, 0.1, 0.1, 0.9, 0.1)}
    views = [
        ("bulk-rna", ALL, ALL, "show", "show"),
        ("bulk-rna", "gastroenterology", ALL, "show", "show"),
        ("bulk-rna", ALL, "clinical-scores", "best", "show"),
        ("bulk-rna", ALL, ALL, "hide", "hide"),
    ]

    rows = _rendered_models(monkeypatch, scores, views)

    assert rows == [{"fam-b"}] * len(views)


def test_a_new_modality_puts_area_and_task_back_on_all(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    monkeypatch.setattr(app, "render_view", lambda *args: "view")
    pages = app._pages(CURRENT)
    by_id = pages.state[0]

    areas, tasks, board, shown = app._on_pill(
        pages,
        "single-cell-rna",
        "bulk-rna",
        "gastroenterology",
        "endotype",
        "hide",
        "show",
    )

    assert areas == {"choices": app.area_choices(by_id, "bulk-rna"), "value": ALL}
    assert tasks == {"choices": app.category_choices(by_id, "bulk-rna"), "value": ALL}
    assert board.startswith('<span hidden data-view="bulk-rna|all|all|hide|show">')
    assert shown == "bulk-rna"


def test_a_pill_of_the_modality_on_screen_keeps_area_and_task(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    monkeypatch.setattr(app, "render_view", lambda *args: "view")
    pages = app._pages(CURRENT)

    areas, tasks, board, shown = app._on_pill(
        pages, "bulk-rna", "bulk-rna", "gastroenterology", "endotype", "hide", "show"
    )

    assert (areas, tasks, shown) == ("skip", "skip", "bulk-rna")
    assert board.startswith(
        '<span hidden data-view="bulk-rna|gastroenterology|endotype|hide|show">'
    )


def test_a_page_load_gives_its_pages_to_the_pills(monkeypatch, registry, boards):
    state = _init(monkeypatch, registry, boards)[9]

    assert isinstance(state, app.Pages)
    assert state.state[0] is registry


def test_a_page_load_gives_the_modality_on_screen_to_the_pills(
    monkeypatch, registry, boards
):
    page = _init(monkeypatch, registry, boards)

    assert page[-1] == page[4]["value"] == "bulk-rna"


class _InlineThread:
    """A thread that runs its target as soon as it starts."""

    def __init__(self, target, args, daemon):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


def _warm_ups(monkeypatch) -> list:
    """Run each warm-up at once, and record the pages it renders."""
    started = []
    monkeypatch.setattr(app, "threading", SimpleNamespace(Thread=_InlineThread))
    monkeypatch.setattr(app, "_render_every_view", started.append)
    monkeypatch.setattr(app.gr, "Tabs", lambda **kwargs: kwargs, raising=False)
    return started


def _page_load() -> "app.Pages":
    """The pages that one page load gives to the pills."""
    return app._init(SimpleNamespace(query_params={}))[9]


def _counted_renders(monkeypatch) -> list:
    """Record each view rendered from scratch."""
    rendered = []
    monkeypatch.setattr(
        app, "render_view", lambda *args: rendered.append(args) or "view"
    )
    return rendered


def test_new_pages_render_every_view_after_their_first_page_load(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    hashes = iter([("a", "commit-a"), ("a", "commit-a"), ("b", "commit-b")])
    monkeypatch.setattr(app, "results_hash", lambda token: next(hashes))
    started = _warm_ups(monkeypatch)

    first, second, third = [_page_load() for _ in range(3)]

    assert second is first
    assert started == [first, third]


def test_the_warm_up_starts_after_the_view_of_the_page_load(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    _warm_ups(monkeypatch)
    steps = []
    monkeypatch.setattr(
        app, "render_view", lambda *args: steps.append("view") or "view"
    )
    monkeypatch.setattr(
        app, "_render_every_view", lambda pages: steps.append("warm-up")
    )

    _page_load()

    assert steps == ["view", "warm-up"]


def test_pages_that_are_not_kept_render_no_other_view(monkeypatch):
    _counted_builds(monkeypatch, {})
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    started = _warm_ups(monkeypatch)

    _page_load()

    assert started == []


def test_the_warm_up_renders_every_view_once(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    rendered = _counted_renders(monkeypatch)
    pages = app._pages(CURRENT)
    views = app._views_of(pages.state[0])

    app._render_every_view(pages)
    for view in views:
        assert app._view_html(pages, *view).endswith("view")

    assert len(set(views)) == len(views) == 4 * 4 * 3 * 2
    assert len(rendered) == len(views)


def test_the_views_nearest_the_default_view_render_first():
    default = ("bulk-rna", ALL, ALL, "best", "show")
    views = app._views_of(dict(REGISTRY))
    clicks = [
        sum(pill != usual for pill, usual in zip(view, default)) for view in views
    ]

    assert views[0] == default
    assert clicks == sorted(clicks)


def test_the_warm_up_stops_once_newer_pages_are_kept(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    pages = app._pages(CURRENT)
    newer = app._built_pages(pages.state, "b", pages.update)
    rendered = []

    def render_view(*args):
        rendered.append(args)
        app.PAGES_BY_VERSION[CURRENT.number] = newer
        return "view"

    monkeypatch.setattr(app, "render_view", render_view)
    app._render_every_view(pages)

    assert len(rendered) == 1


def test_a_view_that_fails_does_not_stop_the_warm_up(monkeypatch):
    _counted_builds(monkeypatch, dict(REGISTRY))
    monkeypatch.setattr(app, "results_hash", lambda token: ("a", "commit-a"))
    pages = app._pages(CURRENT)
    rendered = []

    def render_view(*args):
        rendered.append(args)
        if len(rendered) == 1:
            raise RuntimeError("one view fails")
        return "view"

    monkeypatch.setattr(app, "render_view", render_view)
    app._render_every_view(pages)

    assert len(rendered) == len(app._views_of(pages.state[0]))


def test_the_public_tasks_pill_shows_only_when_a_task_is_public(
    monkeypatch, registry, boards
):
    private = {task_id: {**task, "public": False} for task_id, task in registry.items()}

    shown = _init(monkeypatch, registry, boards)[8]
    hidden = _init(monkeypatch, private, boards)[8]

    assert shown["visible"] is True
    assert hidden["visible"] is False


def test_the_page_loads_no_stylesheet_from_another_site():
    css = Path(app.CSS_PATH).read_text()

    assert 'rel="stylesheet"' not in app.PAGE_HEAD
    assert "@import" not in css


def test_submission_also_saves_its_hvg_concatenation_entry(monkeypatch):
    persisted = []

    summary = _evaluate(monkeypatch, lambda rows, token: persisted.extend(rows))

    by_name = {row["model_name"]: row for row in persisted}
    assert set(by_name) == {"eva-rna-v1", "eva-rna-v1 + HVG"}
    plain, concatenated = by_name["eva-rna-v1"], by_name["eva-rna-v1 + HVG"]
    for column in ("hf_username", "institution", "submission_id", "submitted_at"):
        assert plain[column] == concatenated[column]
    assert "So does **eva-rna-v1 + HVG**" in summary


def test_hvg_failure_still_saves_the_plain_entry(monkeypatch):
    persisted = []

    summary = _evaluate(
        monkeypatch, lambda rows, token: persisted.extend(rows), hvg_fails=True
    )

    assert {row["model_name"] for row in persisted} == {"eva-rna-v1"}
    assert "**eva-rna-v1** is saved" in summary
    assert "So does" not in summary
    assert "`eva-rna-v1 + HVG` entry could not be scored" in summary


def test_the_reply_lists_the_missing_datasets_once(monkeypatch):
    partial = {**_result(), "full_coverage": False, "missing": ["d902"]}

    summary = _evaluate(monkeypatch, lambda rows, token: None, result=partial)

    assert summary.count("missing from file: ['d902']") == 1


def test_hvg_tag_is_reserved(monkeypatch):
    persisted = []

    summary = _evaluate(
        monkeypatch, lambda rows, token: persisted.extend(rows), model="eva + hvg"
    )

    assert persisted == []
    assert "is reserved" in summary


def _check_the_space_build(check: str) -> None:
    """Build the interface in a fresh Python, then run ``check`` on ``demo``.

    Outside a Space, the Gradio login needs a local token, so the env fakes a Space.
    """
    space_env = {
        "SYSTEM": "spaces",
        "SPACE_ID": "owner/space",
        "OAUTH_CLIENT_ID": "client-id",
        "OAUTH_CLIENT_SECRET": "client-secret",
        "OAUTH_SCOPES": "openid profile",
        "OPENID_PROVIDER_URL": "https://huggingface.co",
    }
    subprocess.run(
        [sys.executable, "-c", f"import app; demo = app.build_demo(); {check}"],
        cwd=Path(app.__file__).parent,
        env={**os.environ, **space_env},
        check=True,
    )


def test_the_interface_builds_as_on_the_space():
    """The web form and the ``/submit`` endpoint share one queue."""
    _check_the_space_build(
        "queues = {fn.api_name: fn.concurrency_id for fn in demo.fns.values()}; "
        "assert queues['submit'] == queues['evaluate'] == app.SUBMISSIONS, queues"
    )


def test_an_evaluation_does_not_reload_the_page():
    """The new entry shows only after the next weekly update."""
    assert "pmReload" not in app.TABLE_SORT_JS
    _check_the_space_build(
        "fns = list(demo.fns.values()); "
        "evaluate = next(fn for fn in fns if fn.api_name == 'evaluate'); "
        "after = [fn.js for fn in fns if fn.trigger_after == evaluate._id]; "
        "assert not any(after), after"
    )


def _sent_through_the_loader(content_type: str, body: bytes, length: int) -> list:
    """The messages the loader middleware sends for one response of a fake app."""

    async def fake_app(scope, receive, send):
        headers = [
            (b"content-type", content_type.encode()),
            (b"content-length", str(length).encode()),
        ]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/"}
    asyncio.run(app.LoaderInPage(fake_app)(scope, None, send))
    return sent


def test_the_page_html_brings_the_loader_before_the_app():
    page = b"<html><head></head><body><gradio-app></gradio-app></body></html>"

    start, body = _sent_through_the_loader("text/html; charset=utf-8", page, len(page))

    html = body["body"].decode()
    assert html.index(app.PAGE_LOADER_HEAD) < html.index("</head>")
    assert html.index('<div id="pm-loader"') < html.index("<gradio-app")
    assert dict(start["headers"])[b"content-length"] == str(len(html)).encode()


def test_the_loader_middleware_leaves_other_responses_as_they_are():
    data = _sent_through_the_loader("application/json", b"{}", 2)
    head = _sent_through_the_loader("text/html; charset=utf-8", b"", 64)

    assert data[1]["body"] == b"{}"
    assert dict(head[0]["headers"])[b"content-length"] == b"64"
    assert head[1]["body"] == b""


def test_the_served_page_paints_the_loader_on_the_page_color_first():
    _check_the_space_build(
        "from fastapi import FastAPI; "
        "from fastapi.testclient import TestClient; "
        "import gradio as gr; "
        "server = gr.mount_gradio_app("
        "FastAPI(), demo, '/', app_kwargs=app.APP_KWARGS, theme=app.THEME); "
        "page = TestClient(server).get('/').text; "
        "assert page.index(app.PAGE_LOADER_HEAD) < page.index('</head>'); "
        "assert page.index('<div id=\"pm-loader\"') < page.index('<gradio-app'); "
        "assert '--bg: #EEF0F7;' in page, page[:3000]"
    )


def test_the_page_shows_once_its_first_page_load_fills_it():
    assert 'document.querySelector("#pm-site .pm-nav")' in app.PAGE_READY_JS
    assert "requestAnimationFrame(show)" in app.PAGE_READY_JS
    _check_the_space_build(
        "blocks = demo.blocks.values(); "
        "assert not any(getattr(b, 'elem_id', None) == 'pm-loader' for b in blocks); "
        "fns = list(demo.fns.values()); "
        "init = next(fn for fn in fns if fn.name == '_init'); "
        "assert init.show_progress == 'hidden', init.show_progress; "
        "after = [fn.js for fn in fns if fn.trigger_after == init._id]; "
        "assert after == [app.PAGE_READY_JS], after"
    )


def test_every_pill_click_is_one_direct_request_and_the_last_click_wins():
    _check_the_space_build(
        "fns = [fn for fn in demo.fns.values() "
        "if any(event == 'input' for _, event in fn.targets)]; "
        "modes = [(fn.name, fn.queue, fn.trigger_mode, len(fn.targets)) "
        "for fn in fns]; "
        "assert modes == [('_on_pill', False, 'always_last', 5)], modes"
    )


def test_the_pills_read_and_write_the_modality_on_screen():
    _check_the_space_build(
        "fns = list(demo.fns.values()); "
        "pill = next(fn for fn in fns if fn.name == '_on_pill'); "
        "init = next(fn for fn in fns if fn.name == '_init'); "
        "shown = pill.inputs[1]; "
        "assert type(shown).__name__ == 'State', shown; "
        "assert pill.outputs[-1] is shown and init.outputs[-1] is shown"
    )


def test_the_board_fades_until_it_shows_the_view_of_the_pills():
    css = Path(app.CSS_PATH).read_text()

    assert 'event.target.closest("#pm-controls")' in app.TABLE_SORT_JS
    assert 'classList.add("pm-loading")' in app.TABLE_SORT_JS
    assert '[modality, area, task, hvg, pub].join("|")' in app.VIEW_URL_JS
    assert 'board?.includes(`data-view="${view}"`)' in app.VIEW_URL_JS
    assert 'classList.remove("pm-loading")' in app.VIEW_URL_JS
    assert "html.pm-loading #pm-board { opacity: .5;" in css
    _check_the_space_build(
        "board = next(b for b in demo.blocks.values() "
        "if getattr(b, 'elem_id', None) == 'pm-board'); "
        "fns = list(demo.fns.values()); "
        "pill = next(fn._id for fn in fns if fn.name == '_on_pill'); "
        "steps = [fn for fn in fns "
        "if fn.trigger_after == pill and fn.js == app.VIEW_URL_JS]; "
        "assert [fn.inputs[-1]._id for fn in steps] == [board._id], steps"
    )


def test_a_failed_pill_click_clears_the_fade():
    _check_the_space_build(
        "fns = list(demo.fns.values()); "
        "pill = next(fn._id for fn in fns if fn.name == '_on_pill'); "
        "steps = [fn.js for fn in fns "
        "if fn.trigger_after == pill and fn.trigger_only_on_failure]; "
        "assert steps == [app.CLEAR_LOADING_JS], steps"
    )


def test_a_page_shows_only_the_rows_of_the_current_version(monkeypatch):
    monkeypatch.setattr(app, "_registry_by_id", lambda version: dict(REGISTRY))
    ledger = _ledger(("legacy", "alice", "t901"), ("current", "bob", "t901"))
    ledger["version"] = ["", CURRENT.number]
    monkeypatch.setattr(app, "read_results", lambda token, revision: ledger)

    _, _, rows, version = app._page_state()

    assert list(rows["model_name"]) == ["current"]
    assert version == CURRENT


def test_a_visitor_can_ask_for_a_closed_version(monkeypatch):
    monkeypatch.setattr(app, "VERSIONS", [CURRENT, CLOSED])

    assert app._viewed_version({"version": CLOSED.number}) == CLOSED
    assert app._viewed_version({"version": "9.9"}) == CURRENT
    assert app._viewed_version({}) == CURRENT


def test_submit_always_shows_the_current_version(monkeypatch):
    monkeypatch.setattr(app, "VERSIONS", [CURRENT, CLOSED])

    params = {"version": CLOSED.number, "tab": "submit"}

    assert app._viewed_version(params) == CURRENT


def test_a_closed_version_reads_its_commits_and_its_rows(monkeypatch):
    monkeypatch.delenv("PRIMO_FIXTURE", raising=False)
    revisions = []

    def fetch(value):
        return lambda token, revision: revisions.append(revision) or value

    monkeypatch.setattr(app, "fetch_manifest", fetch([{"id": "d901"}]))
    tasks = [{"task_id": "t901", "dataset_id": "d901"}]
    monkeypatch.setattr(app, "fetch_tasks_registry", fetch(tasks))
    monkeypatch.setattr(app, "fetch_public_task_ids", fetch(set()))
    ledger = _ledger(("old", "alice", "t901"), ("new", "bob", "t901"))
    ledger["version"] = [CLOSED.number, CURRENT.number]
    monkeypatch.setattr(app, "read_results", lambda token, revision: ledger)

    by_id, _, rows, version = app._page_state(CLOSED)

    assert revisions == [CLOSED.data, CLOSED.labels, CLOSED.data]
    assert list(by_id) == ["t901"]
    assert list(rows["model_name"]) == ["old"]
    assert version == CLOSED


def test_the_theme_loads_the_regular_and_bold_fonts_of_the_design():
    assert app.THEME["font"][0] == ("IBM Plex Sans", (400, 700))
    assert app.THEME["font_mono"][0] == ("IBM Plex Mono", (400, 700))


def test_the_page_style_goes_to_launch_as_gradio_6_asks():
    keywords = {
        node.func.attr: {keyword.arg for keyword in node.keywords}
        for node in ast.walk(ast.parse(Path(app.__file__).read_text()))
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") in ("Blocks", "launch")
    }
    style = {"theme", "head", "css_paths", "js"}

    assert style <= keywords["launch"]
    assert not style & keywords["Blocks"]
