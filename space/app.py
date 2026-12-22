"""Gradio front-end for the PRIMO public benchmark.

A top bar navigates five pages: Leaderboard (one ranking, chosen with the
Modality, Therapeutic area and Task pills), Tasks ("what is actually being
tested?"), Submit ("how do I enter?"), Contribute ("what is missing, and how do
I add it?"), Method ("can I trust this?"). Every page is addressable --
``?tab=contribute`` opens a tab and ``?modality=bulk-rna&area=oncology&task=all``
a view; old ``?board=<slug>`` links still open their view. The tab strip is
hidden in CSS; the top bar is the navigation. Its links switch the page in the
browser, with no reload and no fetch. A link to another board version reloads.
``&version=<number>`` shows a closed board version, read-only: its registry at
its pinned commits and the rows it scored. Submit always shows the current one.

Choose one modality and upload its embedding file (rows keyed by ``dataset_id``
+ ``sample_id``); a fixed task probe scores each task (a dataset may carry
several hidden targets). Results roll up into boards -- the whole modality, one
therapeutic area, one task family -- and each board ranks the models that
covered every task our baseline scored, one column per category in its native
metric (AUROC, Pearson, or centered Spearman). The rows are ordered by Elo; no
column averages across metrics. A submission is scored at once, but its reply
gives only its scores on the public tasks: the boards show it after the next
weekly update, on Sunday at 23:59, Paris time (``weekly.py``).

Disclosure policy -- what the public pages may show:
  per task   disease, tissue, area, modality, what is predicted, class names, n, metric
  aggregated the public archives the cohorts sit in, and their licences
  never      study accessions, dataset_id -> cohort, hub keys, per-sample labels,
             pairing identifiers or post-treatment responses
The public tasks are the exception: their labels and responses are published in
the public data repo, and the pages tag them ``Public``.
Naming the accession behind ``d002`` would put every label one GEO download
away, so ``sources`` is collapsed to its archive (NCBI GEO / EMBL-EBI
ArrayExpress) and ``citation`` is never rendered at all. Submitters publish an
institution, and can add a paper link and an author-submission check; legacy private
usernames remain hidden.

Failures are surfaced by who owns them: a bad file tells the submitter exactly
what to fix; an evaluator-side failure says "our side, please retry" and logs
the traceback rather than blaming the submission.

The Space keeps the pages it builds in memory: the registry, the boards, the
persisted results and their HTML. A page load asks the Hub only for the hash of
the results file, and builds the pages again when it changed or when a weekly
update passed. Each view is rendered once per build of the pages, for a page
load or a click on a pill, with no reload and no new fetch. After the first page
load of new pages, a background thread renders every view, so a click on a pill
finds its view ready. A click is one direct request, not a job in the queue. The
pills share one event: a click made while another one runs waits, and only the
last waiting click runs. The page HTML carries one loader, so the loader is the
first and only thing a visitor sees until the first page load has filled the
pages.
"""

import os
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import gradio as gr
import pandas as pd
from boards import (
    ALL,
    PUBLIC,
    Board,
    area_choices,
    board_view,
    build_boards,
    category_choices,
    modality_choices,
    view_board,
    without_public,
)
from evaluator import (
    EMBEDDING,
    EvaluatorError,
    SubmissionError,
    _norm_id,
    fetch_manifest,
    fetch_public_task_ids,
    fetch_tasks_registry,
    manifest_ids,
    score_all,
    scoreable_tasks,
)
from leaderboard import (
    RESERVED_COLUMNS,
    best_of_families,
    best_of_hvg,
    source_repositories,
)
from render import (
    CREDIT,
    PAGE_LOADER_HEAD,
    STALE_NOTICE,
    VERSION_PARAM,
    cta_html,
    evaluation_confirmation,
    evaluation_status,
    hero_html,
    history_html,
    nav_html,
    page_loader,
    render_tasks,
    render_view,
)
from results import (
    BASELINE_TAG,
    HVG_TAG,
    INSTITUTION,
    IS_AUTHOR_SUBMISSION,
    OWNER,
    PAPER_LINK,
    RESULT_COLUMNS,
    SUBMISSION_ID,
    append_results,
    append_submission,
    archive_submission,
    fetch_hvg_reference,
    hvg_name,
    owner_of,
    read_results,
    results_hash,
    task_rows,
    version_rows,
    without_hvg,
)
from scoring import category_means
from starlette.middleware import Middleware
from submit_api import (
    ERROR,
    MAX_FILE_SIZE,
    MIN_INSTITUTION_LETTERS,
    MIN_METHOD_LENGTH,
    PUBLISHED,
    REFUSED,
    SUBMISSIONS,
    SUBMISSIONS_PER_DAY,
    SUBMITTED_AT,
    recent_submissions,
    reply,
    route,
)
from versions import CURRENT, VERSIONS, Version
from weekly import (
    NAMES_PER_WEEK,
    last_update,
    names_this_week,
    next_update,
    shown_rows,
    update_label,
)

HERE = Path(__file__).parent
PAGES_DIR = HERE / "pages"
CSS_PATH = str(HERE / "primo.css")
ALLOWED_PATHS = [str(HERE / "assets")]
SOCIAL_PREVIEW_URL = (
    "https://huggingface.co/spaces/PRIMOmics/primo-eval/resolve/main/"
    "assets/primo-social-preview.png"
)
PAGE_HEAD = f"""
<meta property="og:title" content="PRIMO Benchmark" />
<meta property="og:description" content="A blind benchmark for omics foundation models." />
<meta property="og:image" content="{SOCIAL_PREVIEW_URL}" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:title" content="PRIMO Benchmark" />
<meta name="twitter:description" content="A blind benchmark for omics foundation models." />
<meta name="twitter:image" content="{SOCIAL_PREVIEW_URL}" />
"""

TOKEN = os.environ.get("HF_TOKEN")
TAB_IDS = ("leaderboard", "tasks", "submit", "contribute", "method")
LEGACY_TABS = {"boards": "leaderboard", "board": "leaderboard"}
DEFAULT_MODALITY = "bulk-rna"
SHOW = "show"
BEST = "best"
HIDE = "hide"
TOGGLE_CHOICES = [("Show", SHOW), ("Hide", HIDE)]
HVG_CHOICES = [("Show", SHOW), ("Best", BEST), ("Hide", HIDE)]
DEFAULT_VIEW = (DEFAULT_MODALITY, ALL, ALL, BEST, SHOW)
VIEW_CACHE_SIZE = 1024

THEME = gr.themes.Base(
    font=[gr.themes.LocalFont("IBM Plex Sans", weights=(400, 700)), "sans-serif"],
    font_mono=[gr.themes.LocalFont("IBM Plex Mono", weights=(400, 700)), "monospace"],
).set(body_background_fill="#EEF0F7", body_background_fill_dark="#0A1030")

VIEW_URL_JS = """
(modality, area, task, hvg, pub, board) => {
  const view = [modality, area, task, hvg, pub].join("|");
  if (board?.includes(`data-view="${view}"`)) {
    document.documentElement.classList.remove("pm-loading");
  }
  const url = new URL(window.location.href);
  const values = { modality, area, task, hvg, public: pub };
  const defaults = {
    modality: "bulk-rna", area: "all", task: "all", hvg: "best", public: "show",
  };
  for (const [key, value] of Object.entries(values)) {
    if (!value || value === defaults[key]) url.searchParams.delete(key);
    else url.searchParams.set(key, value);
  }
  url.searchParams.delete("board");
  window.history.replaceState(null, "", url);
}
"""
PAGE_READY_JS = """
() => {
  const show = () => document.querySelector("#pm-site .pm-nav")
    ? document.documentElement.classList.add("pm-ready")
    : requestAnimationFrame(show);
  show();
}
"""
CLEAR_LOADING_JS = '() => document.documentElement.classList.remove("pm-loading")'
RELOAD_NOTE = (
    '<div class="pm-card"><p class="pm-empty">This page is out of date. '
    "Please reload it.</p></div>"
)

SUBMIT_HEAD = (
    '<div class="pm-head"><div><h1>Submit a model</h1>'
    "<p>One model, one modality. Partial coverage is fine within that modality. "
    "You are ranked on every board you cover in full.</p></div></div>"
)
PAGE_HEADS = {
    "contribute": (
        '<div class="pm-head"><div><h1>Contribute</h1>'
        "<p>What PRIMO is missing, and how to add it.</p></div></div>"
    ),
    "method": (
        '<div class="pm-head"><div><h1>Method</h1>'
        "<p>How a model is scored, and what the pages show.</p></div></div>"
    ),
}

MODALITY_CHOICES = [
    ("Bulk RNAseq", "bulk-rna"),
    ("Single-cell RNAseq", "single-cell-rna"),
]

TABLE_SORT_JS = """
() => {
  if (window.pmTableSortBound) return;
  window.pmTableSortBound = true;

  const value = (cell) => {
    const text = cell.dataset.sortValue || cell.textContent.trim();
    if (!text || text.toLowerCase() === "n/a") return { missing: true, text };
    const number = Number(text.replaceAll(",", ""));
    return Number.isFinite(number) ? { missing: false, number, text } : { missing: false, text };
  };

  const sort = (header) => {
    const table = header.closest("table.pm-table");
    const body = table?.tBodies[0];
    if (!body) return;
    const index = Number(header.dataset.sortIndex);
    const direction = header.dataset.sortDirection === "asc" ? -1 : 1;
    const rows = Array.from(body.rows);

    rows.sort((left, right) => {
      const a = value(left.cells[index]);
      const b = value(right.cells[index]);
      if (a.missing || b.missing) return a.missing === b.missing ? 0 : a.missing ? 1 : -1;
      if (a.number !== undefined && b.number !== undefined) return direction * (a.number - b.number);
      return direction * a.text.localeCompare(b.text, undefined, { numeric: true });
    });
    rows.forEach((row) => body.append(row));
    table.querySelectorAll("th.pm-sort").forEach((cell) => {
      cell.dataset.sortDirection = "";
      cell.setAttribute("aria-sort", "none");
    });
    header.dataset.sortDirection = direction === 1 ? "asc" : "desc";
    table.dataset.sorted = index === 0 && direction === 1 ? "" : "true";
    header.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
  };

  document.addEventListener("click", (event) => {
    const header = event.target.closest("th.pm-sort");
    if (header) sort(header);
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#pm-cite-btn")) return;
    document.querySelector("#pm-cite-dialog")?.showModal();
  });
  document.addEventListener("click", (event) => {
    const evaluateButton = event.target.closest(
      "#pm-evaluate button, button#pm-evaluate"
    );
    if (!evaluateButton) return;
    if (evaluateButton.dataset.confirmed === "true") {
      delete evaluateButton.dataset.confirmed;
      return;
    }

    event.preventDefault();
    event.stopImmediatePropagation();
    const dialog = document.querySelector("#pm-evaluation-confirmation");
    if (!dialog) return;
    dialog.returnValue = "";
    dialog.addEventListener("close", () => {
      if (dialog.returnValue !== "confirm") return;
      evaluateButton.dataset.confirmed = "true";
      evaluateButton.click();
    }, { once: true });
    dialog.showModal();
  }, true);
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const header = event.target.closest("th.pm-sort");
    if (!header) return;
    event.preventDefault();
    sort(header);
  });
  document.addEventListener("input", (event) => {
    const box = event.target.closest(".pm-find");
    const table = box?.closest(".pm-more")?.querySelector("table.pm-table");
    if (!table) return;
    const query = box.value.trim().toLowerCase();
    table.querySelectorAll("th[data-score]").forEach((header) => {
      const hidden = !header.textContent.toLowerCase().includes(query);
      for (const row of table.rows) row.cells[header.cellIndex].hidden = hidden;
    });
    const wrap = table.parentElement;
    wrap.scrollLeft = query ? wrap.scrollWidth : 0;
  });
  document.addEventListener("input", (event) => {
    if (!event.target.closest("#pm-controls")) return;
    document.documentElement.classList.add("pm-loading");
  });
  document.addEventListener("mouseover", (event) => {
    const best = event.target.closest('#pm-hvg [data-testid="Best-radio-label"]');
    if (!best) return;
    best.title = "One row per model: its plain row or its + HVG row, " +
      "whichever has the higher Elo on this view.";
  });

  const showTab = (tab) => {
    const button = Array.from(
      document.querySelectorAll('#pm-pages button[role="tab"]')
    ).find((candidate) => candidate.dataset.tabId === tab);
    if (!button) return false;
    button.click();
    document.querySelectorAll(".pm-nav-links a").forEach((link) => {
      const linkTab = new URL(link.href).searchParams.get("tab");
      link.classList.toggle("pm-active", linkTab === tab);
    });
    return true;
  };
  document.addEventListener("click", (event) => {
    const link = event.target.closest('a[target="_self"][href^="?"]');
    if (!link || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const target = new URL(link.href);
    const url = new URL(window.location.href);
    if (target.searchParams.get("version") !== url.searchParams.get("version")) return;
    const tab = target.searchParams.get("tab");
    if (!showTab(tab)) return;
    event.preventDefault();
    if (url.searchParams.get("tab") !== tab) {
      url.searchParams.set("tab", tab);
      window.history.pushState(null, "", url);
    }
    window.scrollTo(0, 0);
  });
  window.addEventListener("popstate", () => {
    const tab = new URL(window.location.href).searchParams.get("tab");
    showTab(tab) || showTab("leaderboard");
  });
}
"""


def _page_text(name: str) -> str:
    """One ``pages/<tab>.md`` per prose tab, named after the tab it fills.

    Editing the site's words never means touching Python. The data pages (Boards,
    Board, Tasks) are generated markup instead.
    """
    return (PAGES_DIR / f"{name}.md").read_text()


def _download_help(modality: str | None) -> str:
    """Show the quickstart command for the selected modality."""
    if not modality:
        return "Select a modality to get its download command."
    return (
        f"```bash\npython quickstart.py --modality {modality} "
        "--out submission.parquet\n```"
    )


def _registry_by_id(version: Version) -> dict[str, dict]:
    """The scoreable tasks of ``version`` by task_id, flagged ``public`` if so.

    ``PRIMO_FIXTURE=1`` swaps the token-gated fetch for the test registry, so the
    app runs offline for local smoke-testing.
    """
    if os.environ.get("PRIMO_FIXTURE"):
        from conftest import REGISTRY

        return {task_id: dict(task) for task_id, task in REGISTRY.items()}
    datasets = manifest_ids(fetch_manifest(TOKEN, version.data))
    registry = scoreable_tasks(fetch_tasks_registry(TOKEN, version.labels), datasets)
    by_id = {_norm_id(task["task_id"]): task for task in registry}
    public = fetch_public_task_ids(TOKEN, version.data)
    return {
        task_id: {**task, PUBLIC: task_id in public} for task_id, task in by_id.items()
    }


PageState = tuple[dict[str, dict], list[Board], pd.DataFrame, Version]
View = tuple[str, str, str, str, str]


def _page_state(version: Version = CURRENT, revision: str | None = None) -> PageState:
    """Registry, boards and results of ``version``, fetched from the Hub.

    The results are read at ``revision``, or at the latest commit. A failed fetch
    yields empty structures so the page renders a "come back later" state
    instead of a stack trace.
    """
    try:
        by_id = _registry_by_id(version)
        rows = version_rows(read_results(TOKEN, revision), version.number)
        return by_id, build_boards(by_id), rows, version
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return {}, [], pd.DataFrame(columns=RESULT_COLUMNS), version


def _about_text(by_id: dict[str, dict]) -> str:
    """Methodology + the archives the cohorts live in, never their accessions.

    The placeholder is substituted, not ``.format``-ed: a page of prose is free
    to contain a brace, and a stray one must not blow up the tab. An unreachable
    registry leaves ``by_id`` empty and the sentence falls back to a generic one.
    """
    repositories = source_repositories(list(by_id.values()))
    return _page_text("about").replace(
        "{repositories}", " and ".join(repositories) or "public archives"
    )


@dataclass(eq=False)
class Pages:
    """The pages of one results file and one weekly update, kept between visits."""

    scores: str
    update: datetime
    state: PageState
    hero: str
    tasks: str
    about: str
    history: str
    cta: str
    warm_up_started: bool = False
    stale: bool = False


PAGES_BY_VERSION: dict[str, Pages] = {}


def _built_pages(state: PageState, scores: str, update: datetime) -> Pages:
    """Render the HTML that the query does not change, as shown at ``update``."""
    by_id, boards, rows, version = state
    df = shown_rows(rows, update)
    stamp = update if version == CURRENT else None
    return Pages(
        scores=scores,
        update=update,
        state=(by_id, boards, df, version),
        hero=hero_html(boards, df, version, stamp),
        tasks=render_tasks(by_id),
        about=_about_text(by_id),
        history=history_html(df, version, stamp),
        cta=cta_html(boards, version),
    )


def _pages(version: Version) -> Pages:
    """The pages of ``version``, built again on new results or a new weekly update.

    The results are read at the commit of their hash, so a failed download
    cannot return an older copy. A failed fetch leaves the new pages without a
    registry, and such pages are never kept: the next visit fetches again. If
    the Hub gives no hash, or the new pages have no registry, the pages built
    last are shown. A row without a valid date shows them too, under a notice
    that the boards are not up to date, until the dates are fixed.
    """
    kept = PAGES_BY_VERSION.get(version.number)
    update = last_update(datetime.now(timezone.utc))
    try:
        scores, commit = results_hash(TOKEN)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return kept or _built_pages(_page_state(version), "", update)
    if kept is not None and (kept.scores, kept.update) == (scores, update):
        kept.stale = False
        return kept
    try:
        pages = _built_pages(_page_state(version, commit), scores, update)
    except EvaluatorError:
        traceback.print_exc()
        return _stale_pages(kept, version, update)
    if not pages.state[0]:
        return kept or pages
    PAGES_BY_VERSION[version.number] = pages
    return pages


def _stale_pages(kept: Pages | None, version: Version, update: datetime) -> Pages:
    """The last pages, or empty ones, flagged as not up to date."""
    pages = kept or _built_pages(
        ({}, [], pd.DataFrame(columns=RESULT_COLUMNS), version), "", update
    )
    pages.stale = True
    return pages


def _summary(result: dict, model_name: str) -> str:
    """The coverage of a scored submission, without its scores."""
    lines = [
        f"**{model_name}**: covered {result['n_datasets_scored']}/"
        f"{result['n_datasets_total']} datasets",
    ]
    if result["full_coverage"]:
        lines.append("\n✅ **full coverage.** You will be ranked on every board.")
    else:
        lines.append(
            "\n⚠️ **partial coverage.** You will be ranked on the boards whose "
            "scored tasks you covered in full, and your scores will appear in each "
            "board's **per-task** table."
        )
        if result["missing"]:
            lines.append(f"- missing from file: {result['missing']}")
        if result["incomplete"]:
            lines.append(f"- could not score: {result['incomplete']}")
    return "\n".join(lines)


def _public_summary(result: dict) -> str:
    """The category means of the public tasks a submission covered, if any."""
    try:
        public = fetch_public_task_ids(TOKEN, CURRENT.data)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return "\n\n⚠️ The scores of the public tasks could not be shown (our side)."
    scores = [
        score for score in result["per_task"] if _norm_id(score.task_id) in public
    ]
    lines = [
        f"- **{category}** ({stats['metric']}) = {stats['mean']:.3f}"
        for category, stats in sorted(category_means(scores).items())
    ]
    if not lines:
        return ""
    return "\n\n**Scores on the public tasks**\n\n" + "\n".join(lines)


def _results_frame() -> pd.DataFrame:
    """Every saved row, shown on the boards or not, or an empty frame on failure.

    A Hugging Face hiccup must not block a submission, so an empty frame leaves
    the name free rather than raising: fail-open on the ownership check and
    on the limits of submissions.
    """
    try:
        return read_results(TOKEN)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return pd.DataFrame(columns=RESULT_COLUMNS)


def _claimed_by(df: pd.DataFrame, model: str) -> str:
    """Who already owns this model name, or ``""``."""
    return owner_of(df, model)


def _score_with_hvg(submission_path: str, modality: str) -> dict | None:
    """Score the submission concatenated with the HVG features, or None on failure.

    The plain scoring already validated the file, so a failure here is ours: it
    is logged and the plain entry is saved alone rather than blocked.
    """
    try:
        return score_all(
            submission_path,
            TOKEN,
            modality=modality,
            representation=EMBEDDING,
            reference=fetch_hvg_reference(TOKEN),
        )
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return None


def run_submission(
    submission_path: str | None,
    modality: str | None,
    model_name: str,
    institution: str,
    is_author_submission: bool,
    email: str,
    paper_link: str,
    hf_model_link: str,
    notes: str,
    username: str | None,
) -> dict:
    """Check, score and save one submission, for the web form and ``/submit``.

    The reply holds the ``status``, ``message`` and ``submission_id`` that
    ``primo submit`` reads. A submission is dated when its checks run, before
    scoring, so its limits, its week and its saved rows all use one time.
    """

    def _refuse(message: str) -> dict:
        return reply(REFUSED, message)

    if not username:
        return _refuse("Please sign in with Hugging Face to submit.")
    if not modality:
        return _refuse("Please select a modality.")
    if not submission_path:
        return _refuse("Please upload a submission file.")
    if not model_name or not model_name.strip():
        return _refuse("Please enter a model name.")
    if not email or not email.strip():
        return _refuse("Please enter a contact email.")
    if sum(char.isalpha() for char in institution or "") < MIN_INSTITUTION_LETTERS:
        return _refuse(
            f"Please enter your institution ({MIN_INSTITUTION_LETTERS} letters or "
            "more), or Independent."
        )
    if len((notes or "").strip()) < MIN_METHOD_LENGTH:
        return _refuse(
            f"Please describe your method in {MIN_METHOD_LENGTH} characters or "
            "more: the model, its training data, and any PRIMO data it saw."
        )
    model = model_name.strip()
    if BASELINE_TAG in model.lower():
        return _refuse(
            f"`{BASELINE_TAG}` is reserved for our reference submissions. Please "
            "pick another model name."
        )
    if HVG_TAG.lower() in model.lower():
        return _refuse(
            f"`{HVG_TAG}` is reserved for the entry we derive from every "
            "submission. Please pick another model name."
        )
    if model in RESERVED_COLUMNS:
        return _refuse(
            f"`{model}` is a column of the per-task table. Please pick another "
            "model name."
        )
    published = _results_frame()
    claimed = _claimed_by(published, model)
    if claimed and claimed != username:
        return _refuse(
            f"The model name `{model}` is already submitted by another HF account. "
            "Resubmission of the same model is allowed only from the same HF account. "
            "Please pick another name."
        )
    now = datetime.now(timezone.utc)
    if recent_submissions(published, username, now) >= SUBMISSIONS_PER_DAY:
        return _refuse(
            f"An account can send {SUBMISSIONS_PER_DAY} submissions in 24 "
            "hours. Please try again later."
        )
    used = names_this_week(published, username, now)
    if model not in used and len(used) >= NAMES_PER_WEEK:
        listed = ", ".join(f"`{name}`" for name in used)
        return _refuse(
            f"An account can submit under {NAMES_PER_WEEK} model names a week. "
            f"This week, you used {listed}. Resubmit under one of them, or wait "
            f"for the next board update, on {update_label(next_update(now))}."
        )
    try:
        result = score_all(
            submission_path, TOKEN, modality=modality, representation=EMBEDDING
        )
    except SubmissionError as error:
        return _refuse(f"❌ {error}")
    except EvaluatorError as error:
        traceback.print_exc()
        return reply(
            ERROR,
            "⚠️ We couldn't evaluate your submission. This is on our side, not your "
            f"file. Please try again in a moment.\n\n`{error}`",
        )
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        return reply(ERROR, f"⚠️ Unexpected evaluation error (our side): {error}")

    summary = _summary(result, model) + _public_summary(result)
    submitted_at = now.strftime(SUBMITTED_AT)
    submission_id = f"{now.strftime('%Y%m%dT%H%M%S.%fZ')}-{uuid4().hex}"
    credits = {
        OWNER: username,
        INSTITUTION: (institution or "").strip(),
        IS_AUTHOR_SUBMISSION: bool(is_author_submission),
        PAPER_LINK: (paper_link or "").strip(),
    }
    rows = task_rows(model, result, submitted_at, submission_id, credits)
    if not rows:
        summary += (
            "\n\n⚠️ No valid scores were produced, so the model was not added to "
            "any board."
        )
        return _refuse(summary)

    hvg_result = _score_with_hvg(submission_path, modality)
    hvg_rows = (
        []
        if hvg_result is None
        else task_rows(
            hvg_name(model), hvg_result, submitted_at, submission_id, credits
        )
    )
    if not hvg_rows:
        summary += (
            f"\n\n⚠️ The `{hvg_name(model)}` entry could not be scored (our side), "
            "so only the plain entry is saved; an earlier "
            f"`{hvg_name(model)}` entry may still show older scores."
        )
    rows += hvg_rows

    meta = {
        "model_name": model,
        "submitted_at": submitted_at,
        SUBMISSION_ID: submission_id,
        "email": email.strip(),
        **credits,
        "hf_model_link": (hf_model_link or "").strip(),
        "notes": (notes or "").strip(),
    }
    try:
        archive_submission(
            submission_path, model, submission_id, modality, submitted_at, TOKEN
        )
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        summary += f"\n\n⚠️ scored, but the embedding archive was not saved: {error}"
        return reply(ERROR, summary)
    try:
        append_submission(meta, TOKEN)
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        summary += f"\n\n⚠️ archived, but the submission details were not saved: {error}"
        return reply(ERROR, summary, submission_id)
    try:
        append_results(rows, TOKEN)
    except Exception as error:  # noqa: BLE001
        traceback.print_exc()
        summary += f"\n\n⚠️ archived, but the leaderboard was not saved: {error}"
        return reply(ERROR, summary, submission_id)

    update = next_update(now)
    saved = datetime.now(timezone.utc)
    if saved < update:
        names = used if model in used else [*used, model]
        summary += (
            f"\n\n✅ **{model}** is saved. It shows on the relevant boards after "
            f"the next update, on {update_label(update)}."
        )
    else:
        names = names_this_week(published, username, saved)
        summary += (
            f"\n\n✅ **{model}** is saved. The weekly update passed while it was "
            "scored, so it already shows on the relevant boards."
        )
    if hvg_rows:
        summary += f" So does **{hvg_name(model)}**."
    summary += f"\n\nModel names used this week: {len(names)} of {NAMES_PER_WEEK}."
    return reply(PUBLISHED, summary, submission_id)


def evaluate(
    submission_path: str,
    modality: str | None,
    model_name: str,
    institution: str,
    is_author_submission: bool,
    email: str,
    paper_link: str,
    hf_model_link: str,
    notes: str,
    profile: gr.OAuthProfile | None,
):
    """The web form: the shared submission path, then the page's answer."""
    return run_submission(
        submission_path,
        modality,
        model_name,
        institution,
        is_author_submission,
        email,
        paper_link,
        hf_model_link,
        notes,
        None if profile is None else profile.username,
    )["message"]


def _landing_tab(params: dict) -> str:
    """Which page a visitor lands on: ``?tab=``, old board links included.

    An unknown ``?tab=`` falls through to the leaderboard rather than selecting
    nothing, which would render the Space with every panel collapsed.
    """
    tab = params.get("tab")
    tab = LEGACY_TABS.get(tab, tab)
    return tab if tab in TAB_IDS else "leaderboard"


def _initial_view(
    params: dict, by_id: dict[str, dict], boards: list[Board]
) -> tuple[str, str, str]:
    """The pills a visitor lands on: an old ``?board=``, else the query, else Bulk."""
    old = next((b for b in boards if b.slug == params.get("board")), None)
    if old is not None:
        return board_view(old, by_id)
    modalities = [slug for _, slug in modality_choices(by_id)]
    modality = params.get("modality")
    if modality not in modalities:
        modality = (
            DEFAULT_MODALITY
            if DEFAULT_MODALITY in modalities or not modalities
            else modalities[0]
        )
    areas = [slug for _, slug in area_choices(by_id, modality)]
    categories = [slug for _, slug in category_choices(by_id, modality)]
    area = params.get("area") if params.get("area") in areas else ALL
    category = params.get("task") if params.get("task") in categories else ALL
    return modality, area, category


def _view_name(by_id: dict[str, dict], modality: str, area: str, category: str) -> str:
    """The view as its pills read, ``Bulk RNAseq · Oncology · All tasks``."""
    modalities = {slug: name for name, slug in modality_choices(by_id)}
    areas = {slug: name for name, slug in area_choices(by_id, modality)}
    categories = {slug: name for name, slug in category_choices(by_id, modality)}
    return " · ".join(
        (
            modalities.get(modality, modality),
            "All areas" if area == ALL else areas.get(area, area),
            "All tasks" if category == ALL else categories.get(category, category),
        )
    )


def _marker(modality: str, area: str, category: str, hvg: str, public: str) -> str:
    """A hidden marker of the pills a board answers."""
    return (
        f'<span hidden data-view="{modality}|{area}|{category}|{hvg}|{public}"></span>'
    )


@lru_cache(maxsize=VIEW_CACHE_SIZE)
def _view_html(
    pages: Pages, modality: str, area: str, category: str, hvg: str, public: str
) -> str:
    """The tables of one view after a marker of its pills, once per build of pages.

    Each family keeps the variant chosen on the public tasks of the modality, so
    the same variant shows on every view of the modality.
    """
    by_id, _, df, _ = pages.state
    df = best_of_families(df, by_id, view_board(by_id, modality, ALL, ALL))
    board = view_board(by_id, modality, area, category)
    if public == HIDE:
        board = without_public(board, by_id)
    if hvg == HIDE:
        df = without_hvg(df)
    elif hvg == BEST:
        df = best_of_hvg(df, by_id, board)
    name = _view_name(by_id, modality, area, category)
    tables = render_view(board, df, by_id, name)
    return _marker(modality, area, category, hvg, public) + tables


def _views_of(by_id: dict[str, dict]) -> list[View]:
    """Every combination of the pills, the fewest clicks from the default first."""
    views = [
        (modality, area, category, hvg, public)
        for _, modality in modality_choices(by_id)
        for _, area in area_choices(by_id, modality)
        for _, category in category_choices(by_id, modality)
        for hvg in (SHOW, BEST, HIDE)
        for public in (SHOW, HIDE)
    ]
    return sorted(
        views,
        key=lambda view: sum(pill != usual for pill, usual in zip(view, DEFAULT_VIEW)),
    )


def _is_kept(pages: Pages) -> bool:
    """Are ``pages`` the ones kept for their board version?"""
    return PAGES_BY_VERSION.get(pages.state[3].number) is pages


def _render_every_view(pages: Pages) -> None:
    """Render every view of ``pages`` into the cache, while they stay kept."""
    for view in _views_of(pages.state[0]):
        if not _is_kept(pages):
            return
        try:
            _view_html(pages, *view)
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def _warm_up(pages: Pages) -> None:
    """Render every view of newly kept ``pages`` in a background thread, once."""
    if pages.warm_up_started or not _is_kept(pages):
        return
    pages.warm_up_started = True
    threading.Thread(target=_render_every_view, args=(pages,), daemon=True).start()


def _on_pill(
    pages: Pages | None,
    shown: str | None,
    modality: str,
    area: str,
    category: str,
    hvg: str,
    public: str,
):
    """The view of the pills; a new modality brings its own area and task pills.

    ``shown`` is the modality on screen. When the modality pill differs from it,
    the area and task pills get the choices of the new modality, both on All.
    Gradio drops the pages of a session whose heartbeat stopped (a laptop asleep, a
    new network) once they are an hour old. A click then shows a note that asks for
    a reload, after the marker of the pills, so the fade ends.
    """
    if pages is None:
        board = _marker(modality, area, category, hvg, public) + RELOAD_NOTE
        return gr.skip(), gr.skip(), board, gr.skip()
    areas, tasks = gr.skip(), gr.skip()
    if modality != shown:
        by_id = pages.state[0]
        areas = gr.Radio(choices=area_choices(by_id, modality), value=ALL)
        tasks = gr.Radio(choices=category_choices(by_id, modality), value=ALL)
        area, category = ALL, ALL
    board = _view_html(pages, modality, area, category, hvg, public)
    return areas, tasks, board, modality


def _viewed_version(params: dict) -> Version:
    """The version a visitor asked for; Submit and unknown numbers get the current."""
    if params.get("tab") == "submit":
        return CURRENT
    number = params.get(VERSION_PARAM)
    return next((listed for listed in VERSIONS if listed.number == number), CURRENT)


def _init(request: gr.Request):
    """Fill every page from the kept pages, on the tab and the view the query asks.

    The pages are returned too, so a click on a pill shows its view without a
    new fetch, and so is the modality on screen. New pages render their other
    views in the background, after the view of this page load.
    """
    params = dict(request.query_params) if request else {}
    pages = _pages(_viewed_version(params))
    by_id, boards, _, version = pages.state
    tab = _landing_tab(params)
    modality, area, category = _initial_view(params, by_id, boards)
    hvg = params["hvg"] if params.get("hvg") in (SHOW, HIDE) else BEST
    public = HIDE if params.get("public") == HIDE else SHOW
    page = (
        gr.Tabs(selected=tab),
        nav_html(tab, version) + (STALE_NOTICE if pages.stale else ""),
        pages.hero,
        _view_html(pages, modality, area, category, hvg, public),
        gr.Radio(choices=modality_choices(by_id), value=modality),
        gr.Radio(choices=area_choices(by_id, modality), value=area),
        gr.Radio(choices=category_choices(by_id, modality), value=category),
        gr.Radio(value=hvg),
        gr.Radio(value=public, visible=any(t.get(PUBLIC) for t in by_id.values())),
        pages,
        pages.tasks,
        pages.about,
        pages.history,
        pages.cta,
        modality,
    )
    _warm_up(pages)
    return page


def _with_loader(page: bytes) -> bytes:
    """The page HTML, with the loader tags in its head and before the app."""
    if b"</head>" not in page or b"<gradio-app" not in page:
        return page
    page = page.replace(b"</head>", PAGE_LOADER_HEAD.encode() + b"</head>", 1)
    return page.replace(b"<gradio-app", page_loader().encode() + b"<gradio-app", 1)


class LoaderInPage:
    """Put the loader in the HTML of the page, so the loader is its first paint.

    Gradio shows its own boot screen, and adds our CSS only once its scripts run.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/":
            await self.app(scope, receive, send)
            return
        start = None
        body = b""

        async def send_page(message):
            nonlocal start, body
            if message["type"] == "http.response.start":
                headers = dict(message["headers"])
                html = headers.get(b"content-type", b"").startswith(b"text/html")
                if html and b"content-encoding" not in headers:
                    start = message
                    return
            if start is None:
                await send(message)
                return
            body += message.get("body", b"")
            if message.get("more_body"):
                return
            page = _with_loader(body)
            if page != body:
                start["headers"] = [
                    (name, value)
                    for name, value in start["headers"]
                    if name != b"content-length"
                ] + [(b"content-length", str(len(page)).encode())]
            await send(start)
            await send({"type": "http.response.body", "body": page})

        await self.app(scope, receive, send_page)


APP_KWARGS = {"middleware": [Middleware(LoaderInPage)]}


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="PRIMO Benchmark", fill_width=True) as demo:
        page_state = gr.State(None)
        shown_modality = gr.State(None)
        with gr.Column(elem_id="pm-site"):
            nav = gr.HTML(padding=False)
            with gr.Tabs(elem_id="pm-pages") as pages:
                with gr.Tab("Leaderboard", id="leaderboard"):
                    hero = gr.HTML(padding=False)
                    with gr.Row(elem_id="pm-controls"):
                        modality_f = gr.Radio(
                            label="Modality", elem_classes=["pm-seg", "pm-seg--main"]
                        )
                        area_f = gr.Radio(
                            label="Therapeutic area",
                            elem_classes=["pm-seg", "pm-seg--line"],
                        )
                        task_f = gr.Radio(
                            label="Task", elem_classes=["pm-seg", "pm-seg--line"]
                        )
                        hvg_f = gr.Radio(
                            HVG_CHOICES,
                            value=BEST,
                            label="+ HVG models",
                            elem_id="pm-hvg",
                            elem_classes=["pm-seg", "pm-seg--minor"],
                        )
                        public_f = gr.Radio(
                            TOGGLE_CHOICES,
                            value=SHOW,
                            label="Public tasks",
                            visible=False,
                            elem_classes=["pm-seg", "pm-seg--minor"],
                        )
                    board_html = gr.HTML(padding=False, elem_id="pm-board")
                    history = gr.HTML(padding=False)
                    cta = gr.HTML(padding=False)
                with gr.Tab("Tasks", id="tasks"):
                    tasks_html = gr.HTML(padding=False)
                with gr.Tab("Submit", id="submit"):
                    gr.HTML(SUBMIT_HEAD, padding=False)
                    with gr.Column(elem_classes=["pm-body"]):
                        with gr.Row(elem_id="pm-submit"):
                            with gr.Column(scale=3):
                                gr.Markdown(
                                    _page_text("submit"),
                                    elem_classes=["pm-prose", "pm-submit-text"],
                                )
                            with gr.Column(scale=2, elem_id="pm-form"):
                                gr.LoginButton()
                                modality_in = gr.Radio(
                                    MODALITY_CHOICES,
                                    label="Modality",
                                    info="One model submission covers one modality.",
                                    elem_classes=["pm-seg", "pm-seg--form"],
                                )
                                download_md = gr.Markdown(
                                    _download_help(None), elem_classes=["pm-hint"]
                                )
                                model_tb = gr.Textbox(
                                    label="Model name",
                                    placeholder="e.g. my-model-v1",
                                    info="Shown on the leaderboard.",
                                )
                                institution_tb = gr.Textbox(
                                    label="Institution",
                                    placeholder="e.g. Example University, or Independent",
                                    info="Shown on the leaderboard.",
                                )
                                author_submission_cb = gr.Checkbox(
                                    label="Submitted by the model's authors",
                                    info="Adds an Authors check next to the model name.",
                                )
                                email_tb = gr.Textbox(
                                    label="Email address",
                                    placeholder="Your contact email",
                                    info="Contact for this submission, kept private.",
                                )
                                notes_tb = gr.Textbox(
                                    label="Method",
                                    placeholder="e.g. pretrained on atlas X, no PRIMO data",
                                    info=(
                                        "The model, its training data, and any PRIMO "
                                        f"data it saw. {MIN_METHOD_LENGTH} characters "
                                        "or more, kept private."
                                    ),
                                )
                                paper_tb = gr.Textbox(
                                    label="Paper link (optional)",
                                    placeholder="https://arxiv.org/abs/...",
                                    info="Links the model name on the leaderboard.",
                                )
                                hf_tb = gr.Textbox(
                                    label="Hugging Face model link (optional)",
                                    placeholder="https://huggingface.co/...",
                                )
                                file_in = gr.File(
                                    label="Submission (.csv / .tsv / .parquet / .npz)",
                                    type="filepath",
                                )
                                run_btn = gr.Button(
                                    "Evaluate",
                                    elem_id="pm-evaluate",
                                    elem_classes=[
                                        "pm-btn",
                                        "pm-btn--primary",
                                        "pm-btn--block",
                                    ],
                                )
                                status_html = gr.HTML(
                                    evaluation_status(), visible=False
                                )
                                gr.HTML(evaluation_confirmation())
                        result_md = gr.Markdown()
                with gr.Tab("Contribute", id="contribute"):
                    gr.HTML(PAGE_HEADS["contribute"], padding=False)
                    with gr.Column(elem_classes=["pm-body", "pm-prose"]):
                        gr.Markdown(_page_text("contribute"))
                with gr.Tab("Method", id="method"):
                    gr.HTML(PAGE_HEADS["method"], padding=False)
                    with gr.Column(elem_classes=["pm-body", "pm-prose"]):
                        about_md = gr.Markdown()
            gr.HTML(CREDIT, padding=False)

        evaluation_event = run_btn.click(
            lambda: gr.update(visible=True),
            None,
            status_html,
            show_progress="hidden",
        ).then(
            evaluate,
            [
                file_in,
                modality_in,
                model_tb,
                institution_tb,
                author_submission_cb,
                email_tb,
                paper_tb,
                hf_tb,
                notes_tb,
            ],
            result_md,
            concurrency_id=SUBMISSIONS,
        )
        gr.api(route(run_submission), api_name="submit", concurrency_id=SUBMISSIONS)
        evaluation_event.then(
            lambda: gr.update(visible=False),
            None,
            status_html,
            show_progress="hidden",
        )
        modality_in.change(_download_help, modality_in, download_md)

        pills = [modality_f, area_f, task_f, hvg_f, public_f]
        pill_event = gr.on(
            [pill.input for pill in pills],
            _on_pill,
            [page_state, shown_modality, *pills],
            [area_f, task_f, board_html, shown_modality],
            show_progress="hidden",
            queue=False,
            trigger_mode="always_last",
        )
        pill_event.then(None, [*pills, board_html], None, js=VIEW_URL_JS)
        pill_event.failure(None, js=CLEAR_LOADING_JS)
        demo.load(
            _init,
            None,
            [
                pages,
                nav,
                hero,
                board_html,
                *pills,
                page_state,
                tasks_html,
                about_md,
                history,
                cta,
                shown_modality,
            ],
            show_progress="hidden",
        ).then(None, js=PAGE_READY_JS)
    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
        allowed_paths=ALLOWED_PATHS,
        max_file_size=MAX_FILE_SIZE,
        theme=THEME,
        head=PAGE_HEAD,
        css_paths=[CSS_PATH],
        js=TABLE_SORT_JS,
        app_kwargs=APP_KWARGS,
    )
