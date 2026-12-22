"""Tests of the ``/submit`` endpoint that ``primo submit`` calls (no network)."""

import ast
import logging
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import app
import gradio as gr
import httpx
import huggingface_hub
import pandas as pd
import pytest
from gradio_client import Client, handle_file
from huggingface_hub.utils import HfHubHTTPError
from submit_api import (
    ERROR,
    FILE_DATA,
    MAX_FILE_SIZE,
    MIN_INSTITUTION_LETTERS,
    MIN_METHOD_LENGTH,
    PUBLISHED,
    REFUSED,
    SUBMISSIONS_PER_DAY,
    SUBMITTED_AT,
    route,
)
from weekly import NAMES_PER_WEEK

from .conftest import METHOD

CLIENT = Path(__file__).parents[1] / "src" / "primomics" / "submit.py"
ALICE = "hf_alice_secret_901"
BOB = "hf_bob_secret_902"
SPACE_TOKEN = "hf_space_secret_909"
ACCOUNTS = {ALICE: "alice", BOB: "bob"}
MONDAY = datetime(2026, 12, 21, 9, 0, tzinfo=UTC)
TUESDAY = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)
WEDNESDAY = datetime(2026, 12, 23, 11, 0, tzinfo=UTC)
TODAY = "2026-12-23 10:00:00.000000"
THIS_WEEK = "2026-12-21 09:00:00.000000"
LAST_WEEK = "2026-12-20 22:58:00.000000"
UPLOAD = {"path": "upload/submission.parquet", "meta": {"_type": FILE_DATA}}
FIELDS = {
    "submission_path": UPLOAD,
    "modality": "bulk-rna",
    "model_name": "model-901",
    "institution": "Example University",
    "is_author_submission": False,
    "email": "person@example.org",
    "paper_link": "",
    "hf_model_link": "",
    "notes": METHOD,
    "token": ALICE,
}


def _client() -> ast.Module:
    return ast.parse(CLIENT.read_text())


def _client_fields() -> list[str]:
    """The names that ``primo submit`` sends, read from its own code."""
    predict = next(
        node
        for node in ast.walk(_client())
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "predict"
    )
    return [keyword.arg for keyword in predict.keywords if keyword.arg != "api_name"]


def _client_constant(name: str):
    """A constant of ``primo submit``, read from its own code."""
    return next(
        ast.literal_eval(node.value)
        for node in _client().body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    )


def _row(model, owner, submission_id, submitted_at, is_baseline=False) -> dict:
    return {
        "model_name": model,
        "hf_username": owner,
        "task_id": "t901",
        "score": 0.5,
        "submitted_at": submitted_at,
        "is_baseline": is_baseline,
        "submission_id": submission_id,
    }


def _names(names, submitted_at, owner="alice") -> list[dict]:
    return [_row(name, owner, f"s-{name}", submitted_at) for name in names]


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


@pytest.fixture
def space(monkeypatch):
    """The Space on a fake Hub, which records what a submission saves and reads it."""
    saved = SimpleNamespace(
        ledger=pd.DataFrame([_row("other-901", "carol", "s-0", "2026-01-01")]),
        whoami=[],
        scored=[],
        archived=[],
        rows=[],
        meta=[],
    )

    class Api:
        def __init__(self, token=None):
            pass

        def whoami(self, token=None):
            saved.whoami.append(token)
            if token not in ACCOUNTS:
                raise HfHubHTTPError(
                    f"401 Unauthorized: invalid token {token}",
                    response=SimpleNamespace(status_code=401, headers={}, request=None),
                )
            return {"name": ACCOUNTS[token]}

    def score_all(path, token, modality, representation, reference=None):
        saved.scored.append(path)
        return _result()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)

    def results_frame():
        if not saved.rows:
            return saved.ledger
        return pd.concat([saved.ledger, pd.DataFrame(saved.rows)], ignore_index=True)

    monkeypatch.setattr(app, "_results_frame", results_frame)
    monkeypatch.setattr(app, "score_all", score_all)
    monkeypatch.setattr(app, "fetch_public_task_ids", lambda token, revision: set())
    monkeypatch.setattr(app, "fetch_hvg_reference", lambda token: "hvg.parquet")
    monkeypatch.setattr(
        app, "archive_submission", lambda *args: saved.archived.append(args)
    )
    monkeypatch.setattr(
        app, "append_results", lambda rows, token: saved.rows.extend(rows)
    )
    monkeypatch.setattr(
        app, "append_submission", lambda meta, token: saved.meta.append(meta)
    )
    return saved


@pytest.fixture
def clock(monkeypatch):
    """The clock of the Space: a Wednesday after the Sunday update, until moved."""
    moment = SimpleNamespace(now=WEDNESDAY)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.now.astimezone(tz)

    monkeypatch.setattr(app, "datetime", Clock)
    return moment


def _send(path: str, fields: dict) -> str:
    """Send ``fields`` through the web form or the ``/submit`` endpoint."""
    if path == "endpoint":
        return route(app.run_submission)(**fields)["message"]
    form = {name: value for name, value in fields.items() if name != "token"}
    form["submission_path"] = fields["submission_path"]["path"]
    profile = SimpleNamespace(username=ACCOUNTS[fields["token"]])
    return app.evaluate(**form, profile=profile)


def test_the_endpoint_takes_exactly_the_fields_of_primo_submit(space):
    assert sorted(_client_fields()) == sorted(FIELDS)

    reply = route(app.run_submission)(
        **{name: FIELDS[name] for name in _client_fields()}
    )

    assert sorted(reply) == sorted(_client_constant("REPLY_KEYS"))
    assert reply["status"] == _client_constant("PUBLISHED") == PUBLISHED
    assert _client_constant("REFUSED") == REFUSED
    assert reply["submission_id"]
    assert set(space.scored) == {UPLOAD["path"]}
    assert {row["hf_username"] for row in space.rows} == {"alice"}


def test_a_name_held_by_another_account_is_refused(space):
    space.ledger = pd.DataFrame([_row("model-901", "bob", "s-1", "2026-01-01")])

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == REFUSED
    assert "already submitted by another HF account" in reply["message"]
    assert "bob" not in reply["message"]
    assert space.scored == space.archived == space.rows == space.meta == []


def test_the_token_is_never_kept_or_shown(space, capsys, caplog):
    unknown = "hf_unknown_secret_903"
    endpoint = route(app.run_submission)

    with caplog.at_level(logging.DEBUG):
        published = endpoint(**FIELDS)
        refused = endpoint(**{**FIELDS, "token": unknown})

    assert published["status"] == PUBLISHED
    assert refused["status"] == REFUSED
    printed = capsys.readouterr()
    kept = [published, refused, space.scored, space.archived, space.rows, space.meta]
    seen = repr(kept) + printed.out + printed.err + caplog.text
    assert ALICE not in seen
    assert unknown not in seen


def test_a_failed_save_of_the_method_publishes_no_scores(space, monkeypatch):
    def fail(meta, token):
        raise RuntimeError("Hub unavailable")

    monkeypatch.setattr(app, "append_submission", fail)

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == ERROR
    assert space.rows == []
    assert "submission details were not saved" in reply["message"]


@pytest.fixture
def hub(monkeypatch):
    """The real ``whoami`` on a fake Hub, in a Space that holds ``SPACE_TOKEN``.

    The Hub records the token of each request and gives the ``answer`` it is set
    to: an HTTP status, or an error to raise instead.
    """
    monkeypatch.setenv("HF_TOKEN", SPACE_TOKEN)
    known = {**ACCOUNTS, SPACE_TOKEN: "space-owner"}
    hub = SimpleNamespace(tokens=[], answer=HTTPStatus.OK)

    def send(client, request, **kwargs):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        hub.tokens.append(token)
        if isinstance(hub.answer, Exception):
            raise hub.answer
        return httpx.Response(
            hub.answer, json={"name": known.get(token)}, request=request
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    return hub


def _core(*fields) -> dict:
    return {"status": PUBLISHED, "message": f"as {fields[-1]}", "submission_id": "s"}


@pytest.mark.parametrize("token", ["", "  ", None, True, 1, ["hf_x"], {"name": "x"}])
def test_only_a_token_string_reaches_whoami(hub, token):
    """For any other value, ``whoami`` falls back to the token of the Space."""
    answer = route(_core)(**{**FIELDS, "token": token})

    assert answer["status"] == REFUSED
    assert hub.tokens == []


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (HTTPStatus.OK, PUBLISHED),
        (HTTPStatus.UNAUTHORIZED, REFUSED),
        (HTTPStatus.FORBIDDEN, REFUSED),
        (HTTPStatus.TOO_MANY_REQUESTS, ERROR),
        (HTTPStatus.SERVICE_UNAVAILABLE, ERROR),
        (httpx.ConnectError("no network"), ERROR),
        (httpx.ReadTimeout("too slow"), ERROR),
    ],
)
def test_only_a_refused_token_is_the_callers_fault(hub, capsys, caplog, answer, status):
    hub.answer = answer

    with caplog.at_level(logging.DEBUG):
        result = route(_core)(**FIELDS)

    assert result["status"] == status
    assert hub.tokens == [ALICE]
    printed = capsys.readouterr()
    assert ALICE not in repr(result) + printed.out + printed.err + caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        "/etc/hosts",
        {"path": "/etc/hosts"},
        {"path": "/etc/hosts", "meta": {"_type": "other"}},
    ],
)
def test_a_file_without_the_upload_marker_is_refused(space, payload):
    """Gradio checks only the paths that carry the marker of an upload."""
    reply = route(app.run_submission)(**{**FIELDS, "submission_path": payload})

    assert reply["status"] == REFUSED
    assert space.whoami == space.scored == []


@pytest.mark.parametrize(
    ("published_today", "status"),
    [(SUBMISSIONS_PER_DAY - 1, PUBLISHED), (SUBMISSIONS_PER_DAY, REFUSED)],
)
def test_an_account_publishes_a_few_submissions_per_day(space, published_today, status):
    now = datetime.now(UTC)
    today = (now - timedelta(hours=1)).strftime(SUBMITTED_AT)
    before = (now - timedelta(days=2)).strftime(SUBMITTED_AT)
    rows = [_row("model-901", "alice", "s-old", before)]
    for index in range(published_today):
        rows.append(_row("model-901", "alice", f"s-{index}", today))
    rows.append(_row("model-901 + HVG", "alice", "s-0", today))
    rows.append(_row("HVG-1200-genes", "alice", "", today, is_baseline=True))
    space.ledger = pd.DataFrame(rows)
    endpoint = route(app.run_submission)

    alice = endpoint(**FIELDS)
    bob = endpoint(**{**FIELDS, "model_name": "model-902", "token": BOB})

    assert alice["status"] == status
    assert bob["status"] == PUBLISHED
    if status == REFUSED:
        assert f"{SUBMISSIONS_PER_DAY} submissions in 24 hours" in alice["message"]


@pytest.mark.parametrize(
    ("used", "status"), [(NAMES_PER_WEEK - 1, PUBLISHED), (NAMES_PER_WEEK, REFUSED)]
)
def test_an_account_submits_under_a_few_names_a_week(space, clock, used, status):
    names = [f"model-9{index + 10}" for index in range(used)]
    space.ledger = pd.DataFrame(
        _names(names, THIS_WEEK) + _names(["model-999"], THIS_WEEK, "bob")
    )

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == status
    if status == PUBLISHED:
        assert (
            f"used this week: {NAMES_PER_WEEK} of {NAMES_PER_WEEK}." in reply["message"]
        )
    else:
        assert f"{NAMES_PER_WEEK} model names a week" in reply["message"]
        assert "`model-910`" in reply["message"]
        assert "Sun 27 Dec, 23:59 (Paris time)" in reply["message"]
        assert space.scored == []


def test_a_name_used_this_week_is_free_to_resubmit(space, clock):
    names = ["model-901", "model-910", "model-911", "model-912"]
    space.ledger = pd.DataFrame(_names(names, THIS_WEEK))

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == PUBLISHED
    assert f"used this week: {NAMES_PER_WEEK} of {NAMES_PER_WEEK}." in reply["message"]


def test_a_name_from_an_earlier_week_counts_again(space, clock):
    names = [f"model-9{index + 10}" for index in range(NAMES_PER_WEEK)]
    space.ledger = pd.DataFrame(
        _names(["model-901"], LAST_WEEK) + _names(names, THIS_WEEK)
    )

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == REFUSED


@pytest.mark.parametrize(
    ("submitted_at", "status"), [(LAST_WEEK, PUBLISHED), (THIS_WEEK, REFUSED)]
)
def test_the_names_count_from_the_sunday_update(space, clock, submitted_at, status):
    names = [f"model-9{index + 10}" for index in range(NAMES_PER_WEEK)]
    space.ledger = pd.DataFrame(_names(names, submitted_at))

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == status


def test_hvg_entries_and_baselines_do_not_count_as_names(space, clock):
    names = [f"model-9{index + 10}" for index in range(NAMES_PER_WEEK - 1)]
    twins = [f"{name} + HVG" for name in names]
    rows = _names(names, THIS_WEEK) + _names(twins, THIS_WEEK)
    rows.append(_row("HVG-1200-genes", "alice", "", THIS_WEEK, is_baseline=True))
    space.ledger = pd.DataFrame(rows)

    reply = route(app.run_submission)(**FIELDS)

    assert reply["status"] == PUBLISHED


def test_a_submission_is_dated_when_its_checks_run(space, clock, monkeypatch):
    """A scoring that ends after the update keeps the week in which it started.

    The entry then shows at once, and the reply counts the names of the new week.
    """
    names = [f"model-9{index + 10}" for index in range(NAMES_PER_WEEK - 1)]
    space.ledger = pd.DataFrame(_names(names, "2026-12-18 09:00:00.000000"))
    clock.now = datetime(2026, 12, 20, 22, 55, tzinfo=UTC)

    def score_all(path, token, modality, representation, reference=None):
        clock.now = datetime(2026, 12, 20, 23, 5, tzinfo=UTC)
        return _result()

    monkeypatch.setattr(app, "score_all", score_all)

    reply = route(app.run_submission)(**FIELDS)

    assert {row["submitted_at"] for row in space.rows} == {"2026-12-20 22:55:00.000000"}
    assert "it already shows on the relevant boards" in reply["message"]
    assert "after the next update" not in reply["message"]
    assert f"used this week: 0 of {NAMES_PER_WEEK}." in reply["message"]


@pytest.mark.parametrize("path", ["form", "endpoint"])
@pytest.mark.parametrize(
    ("submitted_at", "names", "refusal"),
    [
        (
            TODAY,
            ["model-901"] * SUBMISSIONS_PER_DAY,
            f"{SUBMISSIONS_PER_DAY} submissions in 24 hours",
        ),
        (
            THIS_WEEK,
            [f"model-9{index + 10}" for index in range(NAMES_PER_WEEK)],
            f"{NAMES_PER_WEEK} model names a week",
        ),
    ],
    ids=["day", "week"],
)
def test_the_form_and_the_endpoint_apply_the_same_limits(
    space, clock, path, submitted_at, names, refusal
):
    space.ledger = pd.DataFrame(
        [
            _row(name, "alice", f"s-{index}", submitted_at)
            for index, name in enumerate(names)
        ]
    )

    message = _send(path, FIELDS)

    assert refusal in message
    assert space.scored == []


def test_the_form_and_the_endpoint_add_up_to_one_daily_count(space, clock):
    paths = [("form", "endpoint")[index % 2] for index in range(SUBMISSIONS_PER_DAY)]
    for path in paths:
        assert "is saved" in _send(path, FIELDS)

    for path in ("form", "endpoint"):
        assert f"{SUBMISSIONS_PER_DAY} submissions in 24 hours" in _send(path, FIELDS)


def test_the_form_and_the_endpoint_add_up_to_one_weekly_count(space, clock):
    for moment, path, name in [
        (MONDAY, "form", "model-910"),
        (MONDAY, "endpoint", "model-911"),
        (TUESDAY, "form", "model-912"),
        (TUESDAY, "endpoint", "model-913"),
    ]:
        clock.now = moment
        assert "is saved" in _send(path, {**FIELDS, "model_name": name})
    clock.now = WEDNESDAY

    for path in ("form", "endpoint"):
        assert f"{NAMES_PER_WEEK} model names a week" in _send(path, FIELDS)
        assert "is saved" in _send(path, {**FIELDS, "model_name": "model-910"})


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("institution", " ", "Please enter your institution"),
        ("institution", "n/a", "Please enter your institution"),
        ("notes", " " * MIN_METHOD_LENGTH, "Please describe your method"),
        ("notes", "x" * (MIN_METHOD_LENGTH - 1), "Please describe your method"),
    ],
)
def test_a_submission_needs_an_institution_and_a_method(space, field, value, refusal):
    reply = route(app.run_submission)(**{**FIELDS, field: value})

    assert reply["status"] == REFUSED
    assert refusal in reply["message"]
    assert space.scored == space.archived == space.rows == space.meta == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("institution", "MIT"), ("notes", "x" * MIN_METHOD_LENGTH)],
)
def test_the_minimum_lengths_are_enough(space, field, value):
    reply = route(app.run_submission)(**{**FIELDS, field: value})

    assert reply["status"] == PUBLISHED


def test_primo_submit_knows_the_file_limit_of_the_space():
    assert _client_constant("MAX_FILE_BYTES") == MAX_FILE_SIZE


def test_primo_submit_knows_the_minimum_lengths_of_the_space():
    assert _client_constant("MIN_INSTITUTION_LETTERS") == MIN_INSTITUTION_LETTERS
    assert _client_constant("MIN_METHOD_LENGTH") == MIN_METHOD_LENGTH


def test_the_submit_page_gives_the_limits():
    page = " ".join(app._page_text("submit").split())

    assert f"{SUBMISSIONS_PER_DAY} submissions in 24 hours" in page
    assert f"{NAMES_PER_WEEK} model names a week" in page
    assert "once a week, on Sunday at 23:59 (Paris time)" in page
    assert f"{MAX_FILE_SIZE // 1_000_000} MB" in page


def test_the_space_launches_with_the_file_limit():
    launch = next(
        node
        for node in ast.walk(ast.parse(Path(app.__file__).read_text()))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "launch"
    )
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in launch.keywords}
    assert keywords.get("max_file_size") == "MAX_FILE_SIZE"


@pytest.fixture
def served(space):
    """The endpoint on a local Gradio server, which checks the files it receives."""
    with gr.Blocks(analytics_enabled=False) as demo:
        gr.api(route(app.run_submission), api_name="submit")
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    yield url
    demo.close()


def test_a_file_sent_like_primo_submit_reaches_the_scorer(served, space, tmp_path):
    sent = tmp_path / "submission.parquet"
    sent.write_bytes(b"embeddings of model-901")
    client = Client(
        served, verbose=False, download_files=False, analytics_enabled=False
    )

    reply = client.predict(
        **{**FIELDS, "submission_path": handle_file(str(sent))}, api_name="/submit"
    )

    assert reply["status"] == PUBLISHED
    [scored] = set(space.scored)
    assert Path(scored) != sent
    assert Path(scored).name == sent.name
    assert Path(scored).read_bytes() == sent.read_bytes()


def test_gradio_refuses_a_marked_path_that_was_not_uploaded(served, space, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("a file of the Space")
    marked = {"path": str(secret), "meta": {"_type": FILE_DATA}}
    call = f"{served}gradio_api/call/submit"

    data = list({**FIELDS, "submission_path": marked}.values())
    event = httpx.post(call, json={"data": data}, timeout=30).json()["event_id"]
    answer = httpx.get(f"{call}/{event}", timeout=30).text

    assert "event: error" in answer
    assert space.whoami == space.scored == []
