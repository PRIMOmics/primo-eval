"""Table building for the PRIMO front-end: persisted results + registry -> frames.

Kept apart from Gradio and from any I/O so it unit-tests without a network
(``app.py`` fetches and renders, ``boards.py`` decides what a board *is*).

``ranked_table`` lists only models that covered EVERY task the Elo anchor
scored, so a partial run cannot win by skipping the hard cohorts.
``per_task_table`` keeps partial submissions and is never a ranking.

Our baselines rank where their score puts them: pinning one to the bottom would
hide a foundation model losing to an information-rich expression baseline. Task
metadata is read defensively, so an old registry yields blank cells rather than
a broken page.
"""

import json
import math

import numpy as np
import pandas as pd
from boards import (
    PUBLIC,
    Board,
    label,
    metric_label,
    modality_label,
)
from evaluator import _norm_id
from results import (
    INSTITUTION,
    IS_AUTHOR_SUBMISSION,
    IS_BASELINE,
    MODEL_NAME,
    PAPER_LINK,
    SUBMISSION_ID,
    Family,
    display_name,
    family_of,
    hvg_name,
    split_hvg_name,
    with_author_submission_flag,
    with_baseline_flag,
    with_institution,
    with_paper_link,
    with_submission_id,
)
from scipy.optimize import minimize
from scipy.special import expit
from scoring import TaskScore, category_means, sort_key

EMPTY_RANKED_COLUMNS = ["Model"]
EMPTY_PER_TASK_COLUMNS = ["Task"]
PODIUM_SIZE = 3
SCORE_DECIMALS = 3
ELO_START = 1000.0
ELO_SCALE = 400 / math.log(10)
ELO_REGULARIZATION = 0.1
ELO_ANCHOR_MODEL = "HVG-1200-genes"
BEST_OF = "best_of"
FAMILY_SUBMISSIONS = "family_submissions"


class ModelCell(str):
    """String-compatible model label with paper-link and chip metadata.

    ``is_hvg`` marks a ``<model> + HVG`` entry, whose label is the parent name.
    ``is_baseline`` marks one of our baselines, whose label keeps its
    ``(baseline)`` tag so it never merges with a model of the same name.
    ``best_of`` is the number of variants that a family compared to keep this
    entry, or 0. The page shows the flags and ``best_of`` as chips.
    """

    paper_link: str
    is_author_submission: bool
    is_hvg: bool
    is_baseline: bool
    best_of: int

    def __new__(
        cls,
        label: str,
        paper_link: str,
        is_author_submission: bool,
        is_hvg: bool = False,
        is_baseline: bool = False,
        best_of: int = 0,
    ) -> "ModelCell":
        cell = super().__new__(cls, label)
        cell.paper_link = paper_link
        cell.is_author_submission = is_author_submission
        cell.is_hvg = is_hvg
        cell.is_baseline = is_baseline
        cell.best_of = best_of
        return cell


class TaskCell(str):
    """String-compatible task title flagged when its labels are public."""

    is_public: bool

    def __new__(cls, title: str, is_public: bool) -> "TaskCell":
        cell = super().__new__(cls, title)
        cell.is_public = is_public
        return cell


def _task_cell(task: dict) -> TaskCell:
    """The task's title, or its id when it has none."""
    return TaskCell(
        str(task.get("title") or task.get("task_id", "")), bool(task.get(PUBLIC))
    )


def _round(value: float | None) -> float | None:
    """Round for display; anything non-finite becomes a blank cell, not ``-inf``."""
    if value is None or not math.isfinite(value):
        return None
    return round(value, SCORE_DECIMALS)


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the credit columns and add the tiebreak key rows are ordered by.

    ``_submission_key`` falls back to the timestamp for rows written before
    ``submission_id`` existed, so legacy rows still order deterministically.
    """
    flagged = with_submission_id(
        with_paper_link(
            with_author_submission_flag(with_institution(with_baseline_flag(df)))
        )
    )
    if flagged.empty:
        return flagged
    key = flagged[SUBMISSION_ID].mask(
        flagged[SUBMISSION_ID] == "", "legacy:" + flagged["submitted_at"].astype(str)
    )
    return flagged.assign(
        _submission_key=key, _task=flagged["task_id"].map(_norm_id)
    ).sort_values(["submitted_at", "_submission_key"])


def latest_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps the most recent result for each ``(name, is_baseline, task)`` slot.

    An entry is the accumulated set of its slots, not one submission: a later
    submission fills the tasks it covers and leaves the rest standing.

    Parameters
    ----------
    df : pd.DataFrame
        Persisted result rows.

    Returns
    -------
    pd.DataFrame
        One row per slot, credit columns normalised.
    """
    ordered = _ordered(df)
    if ordered.empty:
        return ordered
    return (
        ordered.groupby([MODEL_NAME, IS_BASELINE, "_task"], as_index=False)
        .tail(1)
        .drop(columns=["_submission_key", "_task"])
    )


def submission_counts(df: pd.DataFrame) -> dict[tuple[str, bool], int]:
    """Counts how many times each entry's most-rewritten task was submitted.

    Parameters
    ----------
    df : pd.DataFrame
        Persisted result rows.

    Returns
    -------
    dict[tuple[str, bool], int]
        Count keyed by ``(model_name, is_baseline)``.
    """
    flagged = with_baseline_flag(df)
    if flagged.empty:
        return {}
    per_task = (
        flagged.assign(_task=flagged["task_id"].map(_norm_id))
        .groupby([MODEL_NAME, IS_BASELINE, "_task"])
        .size()
    )
    return {
        (str(model), bool(is_baseline)): int(count)
        for (model, is_baseline), count in per_task.groupby(
            level=[MODEL_NAME, IS_BASELINE]
        )
        .max()
        .items()
    }


def scores_from_rows(rows: pd.DataFrame, by_id: dict[str, dict]) -> list[TaskScore]:
    """Rebuilds one submission's task scores from persisted rows and the registry.

    Parameters
    ----------
    rows : pd.DataFrame
        Result rows of a single entry.
    by_id : dict[str, dict]
        Task registry keyed by task id.

    Returns
    -------
    list[TaskScore]
        One score per row, joined by ``task_id``. Retired tasks are dropped.
    """
    out = []
    for _, r in rows.iterrows():
        task_id = _norm_id(r["task_id"])
        meta = by_id.get(task_id)
        if meta is None:
            continue
        out.append(
            TaskScore(
                task_id=task_id,
                dataset_id=_norm_id(meta["dataset_id"]),
                category=str(meta["category"]),
                metric=str(meta["metric"]),
                score=float(r["score"]),
                n_samples=0,
            )
        )
    return out


def _board_registry(by_id: dict[str, dict], board: Board) -> dict[str, dict]:
    return {tid: meta for tid, meta in by_id.items() if tid in board.task_ids}


def _stored_repeat_scores(row: pd.Series) -> tuple[float, ...]:
    """Read finite persisted repeat scores, or return an empty tuple."""
    raw = row.get("repeat_scores")
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, list) or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in parsed
            ):
                return ()
            values = tuple(float(value) for value in parsed)
            if values and all(math.isfinite(value) for value in values):
                return values
        except (
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
            json.JSONDecodeError,
        ):
            pass
    return ()


def _repeat_scores(row: pd.Series) -> tuple[float, ...]:
    """Read persisted repeat scores, falling back to one legacy task score."""
    values = _stored_repeat_scores(row)
    if values:
        return values
    return (float(row["score"]),)


def _paired_splits(
    left: tuple[float, ...], right: tuple[float, ...]
) -> list[tuple[float, ...]]:
    """Lines two entries up split by split; the shorter record plays its mean.

    Pairwise, never board-wide: aligning on the longest record on the board
    would flatten two three-split entries the day a six-split one is published.
    """
    splits = max(len(left), len(right))
    return [
        column if len(column) == splits else (float(np.mean(column)),) * splits
        for column in (left, right)
    ]


def _is_anchor(model: str, is_baseline: bool) -> bool:
    """Is this the Elo anchor? Matched on ``(name, is_baseline)``, not the name."""
    return is_baseline and model == ELO_ANCHOR_MODEL


def _credit_row(rows: pd.DataFrame) -> pd.Series:
    """The most recent slot carrying an institution or a paper link.

    Its paper link and Authors check fall back to the entry's other slots, so a
    later partial submission that leaves them blank does not clear them. A full
    resubmission replaces every slot, so it replaces these credits too.
    """
    credited = rows[(rows[INSTITUTION] != "") | (rows[PAPER_LINK] != "")]
    credits = (credited if not credited.empty else rows).iloc[-1].copy()
    links = rows.loc[rows[PAPER_LINK] != "", PAPER_LINK]
    if not links.empty:
        credits[PAPER_LINK] = links.iloc[-1]
    credits[IS_AUTHOR_SUBMISSION] = bool(rows[IS_AUTHOR_SUBMISSION].any())
    return credits


def _column_max(rows: pd.DataFrame, column: str) -> int:
    """The largest value of a count that ``best_of_families`` adds, or 0."""
    return int(rows[column].max()) if column in rows else 0


def _entries(df: pd.DataFrame, by_id: dict[str, dict], board: Board) -> list[dict]:
    """Rank-ready entries for every model covering the board's scored tasks.

    The anchor decides which tasks count. Without it every finitely-scored task
    counts and the Elo scale falls back to mean-centred, decided per board.
    """
    scoped = _board_registry(by_id, board)
    latest = latest_only(df)
    if latest.empty:
        return []
    on_board = latest[latest["task_id"].map(_norm_id).isin(list(board.task_ids))]
    anchor_rows = on_board[
        [
            _is_anchor(str(model), bool(flag))
            for model, flag in zip(on_board[MODEL_NAME], on_board[IS_BASELINE])
        ]
    ]
    ranked_rows = on_board if anchor_rows.empty else anchor_rows
    scored_tasks = {
        _norm_id(row["task_id"])
        for _, row in ranked_rows.iterrows()
        if math.isfinite(float(row["score"]))
    }
    if not scored_tasks:
        return []

    counts = submission_counts(df)
    entries = []
    for (model, is_baseline), rows in latest.groupby([MODEL_NAME, IS_BASELINE]):
        submitted = rows["submitted_at"].max()
        credits = _credit_row(rows)
        task_rows = rows[
            rows["task_id"].map(_norm_id).isin(list(scored_tasks))
            & rows["score"].map(lambda score: math.isfinite(float(score)))
        ]
        if len(task_rows["task_id"].map(_norm_id).unique()) != len(scored_tasks):
            continue
        categories = category_means(scores_from_rows(task_rows, scoped))
        task_scores = {
            _norm_id(row["task_id"]): float(row["score"])
            for _, row in task_rows.iterrows()
        }
        repeat_scores = {
            _norm_id(row["task_id"]): _repeat_scores(row)
            for _, row in task_rows.iterrows()
        }
        entries.append(
            {
                "model_name": model,
                "institution": credits[INSTITUTION],
                "paper_link": credits[PAPER_LINK],
                "is_author_submission": bool(credits[IS_AUTHOR_SUBMISSION]),
                "submission_id": credits[SUBMISSION_ID],
                "submitted_at": submitted,
                "n_submissions": _column_max(rows, FAMILY_SUBMISSIONS)
                or counts.get((str(model), bool(is_baseline)), 1),
                "categories": categories,
                "rank": sort_key(categories),
                "is_baseline": bool(is_baseline),
                "best_of": _column_max(rows, BEST_OF),
                "task_scores": task_scores,
                "repeat_scores": repeat_scores,
            }
        )
    if not entries:
        return entries
    shared = set.intersection(*(set(entry["task_scores"]) for entry in entries))
    _comparison_stats(entries, shared)
    return sorted(entries, key=lambda entry: (-entry["elo"], -entry["rank"]))


def _comparison_stats(entries: list[dict], task_ids: set[str]) -> None:
    """Add Bradley-Terry Elo and mean rank to ``entries`` in place.

    Battles are played split by split, a pair's splits sharing weight one per
    task. ``ELO_ANCHOR_MODEL`` is pinned during the fit, not shifted after,
    because the ridge penalty shrinks toward whichever model is pinned. Entries
    are keyed by position: two of them can share a name.
    """
    if not entries:
        return
    indices = list(range(len(entries)))
    ranks: dict[int, list[float]] = {index: [] for index in indices}
    battles: list[tuple[int, int, float, float]] = []
    for task_id in sorted(task_ids):
        scores = [entry["task_scores"][task_id] for entry in entries]
        ordered = sorted(
            indices, key=lambda index: (-scores[index], entries[index]["model_name"])
        )
        for index in indices:
            tied_positions = [
                rank
                for rank, other in enumerate(ordered, start=1)
                if scores[other] == scores[index]
            ]
            ranks[index].append(sum(tied_positions) / len(tied_positions))
        for index in indices:
            for opponent in indices[index + 1 :]:
                left, right = _paired_splits(
                    entries[index]["repeat_scores"][task_id],
                    entries[opponent]["repeat_scores"][task_id],
                )
                for ours, theirs in zip(left, right):
                    outcome = 1.0 if ours > theirs else (0.5 if ours == theirs else 0.0)
                    battles.append((index, opponent, outcome, 1 / len(left)))

    anchor = next(
        (
            index
            for index, entry in enumerate(entries)
            if _is_anchor(entry["model_name"], entry["is_baseline"])
        ),
        None,
    )
    pinned = len(entries) - 1 if anchor is None else anchor
    battle_table = np.array(battles, dtype=float).reshape(-1, 4)
    lefts, rights = battle_table[:, 0].astype(int), battle_table[:, 1].astype(int)
    weights = battle_table[:, 3]
    weighted_outcomes = weights * battle_table[:, 2]

    def objective(theta_free: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.insert(theta_free, pinned, 0.0)
        delta = theta[lefts] - theta[rights]
        loss = np.sum(weights * np.logaddexp(0.0, delta) - weighted_outcomes * delta)
        error = weights * expit(delta) - weighted_outcomes
        gradient = np.bincount(lefts, error, len(entries)) - np.bincount(
            rights, error, len(entries)
        )
        loss += ELO_REGULARIZATION * float(np.dot(theta, theta)) / 2
        gradient += ELO_REGULARIZATION * theta
        return float(loss), np.delete(gradient, pinned)

    if battles and len(entries) > 1:
        fit = minimize(
            objective,
            np.zeros(len(entries) - 1),
            jac=True,
            method="L-BFGS-B",
        )
        theta = np.insert(fit.x, pinned, 0.0) if fit.success else np.zeros(len(entries))
        if anchor is None:
            theta -= theta.mean()
        ratings = ELO_START + ELO_SCALE * theta
    else:
        ratings = np.full(len(entries), ELO_START)
    for index, entry in enumerate(entries):
        entry["elo"] = float(ratings[index])
        entry["mean_rank"] = (
            float(np.mean(ranks[index])) if ranks[index] else float("nan")
        )


def ranked_table(
    df: pd.DataFrame, by_id: dict[str, dict], board: Board
) -> pd.DataFrame:
    """Ranks the models that covered every task of ``board`` the anchor scored.

    Parameters
    ----------
    df : pd.DataFrame
        Persisted result rows.
    by_id : dict[str, dict]
        Task registry keyed by task id.
    board : Board
        Board to rank.

    Returns
    -------
    pd.DataFrame
        One row per ranked model, one column per task category in its native
        metric. Empty when no model has full coverage.
    """
    entries = _entries(df, by_id, board)
    if not entries:
        return pd.DataFrame(columns=EMPTY_RANKED_COLUMNS)

    columns = sorted({cat for e in entries for cat in e["categories"]})
    metric_of: dict[str, str] = {}
    for entry in entries:
        for cat, stats in entry["categories"].items():
            metric_of.setdefault(cat, stats["metric"])

    rows = []
    for position, entry in enumerate(entries, start=1):
        categories = entry["categories"]
        name, is_hvg = split_hvg_name(str(entry["model_name"]))
        model = ModelCell(
            display_name(name, entry["is_baseline"]),
            entry["paper_link"],
            entry["is_author_submission"],
            is_hvg,
            entry["is_baseline"],
            entry["best_of"],
        )
        row = {
            "Rank": position,
            "Model": model,
            "Institution": entry["institution"] or None,
            "Elo": round(entry["elo"]),
            "Mean rank": _round(entry["mean_rank"]),
            "Submissions count": (
                None if entry["is_baseline"] else entry["n_submissions"]
            ),
        }
        for cat in columns:
            header = f"{label(cat)} ({metric_label(metric_of[cat])})"
            row[header] = _round(categories[cat]["mean"]) if cat in categories else None
        rows.append(row)
    table = pd.DataFrame(rows)
    table["Submissions count"] = table["Submissions count"].astype("Int64")
    return table


def best_of_hvg(df: pd.DataFrame, by_id: dict[str, dict], board: Board) -> pd.DataFrame:
    """Keep, of each model and its ``+ HVG`` entry, the one with more Elo on ``board``.

    Both entries play in the same fit. A ranked entry beats an unranked one. The
    plain entry stays on a tie, and when neither entry is ranked. Baselines stay.
    """
    elo = {
        str(entry["model_name"]): entry["elo"]
        for entry in _entries(df, by_id, board)
        if not entry["is_baseline"]
    }
    flagged = with_baseline_flag(df)
    kept = []
    for model, is_baseline in zip(
        flagged[MODEL_NAME].astype(str), flagged[IS_BASELINE]
    ):
        parent, is_hvg = split_hvg_name(model)
        hvg_wins = elo.get(hvg_name(parent), -math.inf) > elo.get(parent, -math.inf)
        kept.append(bool(is_baseline) or is_hvg == hvg_wins)
    return df[np.array(kept, dtype=bool)]


def best_of_families(
    df: pd.DataFrame, by_id: dict[str, dict], board: Board
) -> pd.DataFrame:
    """Keep, of each family, the variant with the best mean on the public tasks.

    ``board`` holds a whole modality. The mean is ``sort_key``, the mean of the
    category means, of the plain entry of each variant: no other entry plays a
    part. A variant needs a finite score on every task of ``board`` to be
    compared, and when no variant has one, every variant stays. On a tie, the
    variant listed first stays. A ``+ HVG`` entry follows its variant. The rows of
    a kept variant carry ``BEST_OF``, the number of variants compared when it is 2
    or more, and ``FAMILY_SUBMISSIONS``, the highest submission count among the
    entries of the family of the same kind, plain or ``+ HVG``.
    """
    public = {task_id for task_id in board.task_ids if by_id[task_id].get(PUBLIC)}
    flagged = with_baseline_flag(df)
    latest = latest_only(flagged)
    means: dict[Family, dict[str, float]] = {}
    if public and not latest.empty:
        for model, rows in latest[~latest[IS_BASELINE]].groupby(MODEL_NAME):
            family = family_of(str(model))
            if family is None or split_hvg_name(str(model))[1]:
                continue
            finite = rows[rows["score"].map(lambda score: math.isfinite(float(score)))]
            if board.task_ids <= set(finite["task_id"].map(_norm_id)):
                scored = finite[finite["task_id"].map(_norm_id).isin(public)]
                categories = category_means(scores_from_rows(scored, by_id))
                means.setdefault(family, {})[str(model)] = sort_key(categories)
    counts = submission_counts(flagged)
    best_of: dict[str, int] = {}
    submitted: dict[str, int] = {}
    for family, by_name in means.items():
        kept = max(family.variants, key=lambda name: by_name.get(name, -math.inf))
        for entry, entries in (
            (kept, family.variants),
            (hvg_name(kept), [hvg_name(name) for name in family.variants]),
        ):
            best_of[entry] = len(by_name) if len(by_name) > 1 else 0
            submitted[entry] = max(counts.get((name, False), 0) for name in entries)
    hidden = {name for family in means for name in family.variants} - set(best_of)
    parents = flagged[MODEL_NAME].astype(str).map(lambda name: split_hvg_name(name)[0])
    ours = flagged[IS_BASELINE].to_numpy(dtype=bool)
    shown = ours | ~parents.isin(hidden).to_numpy(dtype=bool)
    theirs = flagged[MODEL_NAME].astype(str).where(~flagged[IS_BASELINE], "")
    return df[shown].assign(
        **{
            column: theirs.map(values).fillna(0).astype(int).to_numpy()[shown]
            for column, values in ((BEST_OF, best_of), (FAMILY_SUBMISSIONS, submitted))
        }
    )


RESERVED_COLUMNS = frozenset({"Task", "Family", "Area", "Modality", "Metric", "Best"})


def per_task_table(
    df: pd.DataFrame, by_id: dict[str, dict], board: Board
) -> pd.DataFrame:
    """Builds the per-task table: one row per task, one column per model.

    Partial submissions are kept, unlike in ``ranked_table``. Model names become
    column names, hence ``RESERVED_COLUMNS``: a model called ``Task`` would
    overwrite every task title.

    Parameters
    ----------
    df : pd.DataFrame
        Persisted result rows.
    by_id : dict[str, dict]
        Task registry keyed by task id.
    board : Board
        Board whose tasks the table is restricted to.

    Returns
    -------
    pd.DataFrame
        Task rows and model columns ordered by mean over the board, plus a
        ``Best`` column naming the leading model. ``attrs["podiums"]`` lists
        the leading models of each row, best first, ranked on unrounded scores.
        ``attrs["best_of"]`` maps each model that a family keeps to the number
        of variants compared, when it is 2 or more.
    """
    scoped = _board_registry(by_id, board)
    if df.empty or not scoped:
        return pd.DataFrame(columns=EMPTY_PER_TASK_COLUMNS)

    scores: dict[tuple[str, str], float] = {}
    repeat_sd: dict[tuple[str, str], tuple[float, int]] = {}
    best_of: dict[str, int] = {}
    for _, r in latest_only(df).iterrows():
        task_id = _norm_id(r["task_id"])
        if task_id in scoped:
            model = display_name(str(r[MODEL_NAME]), bool(r[IS_BASELINE]))
            scores[(task_id, model)] = float(r["score"])
            if r.get(BEST_OF, 0):
                best_of[model] = int(r[BEST_OF])
            repeats = _stored_repeat_scores(r)
            if len(repeats) > 1:
                repeat_sd[(task_id, model)] = (
                    float(np.std(repeats, ddof=1)),
                    len(repeats),
                )
    if not scores:
        return pd.DataFrame(columns=EMPTY_PER_TASK_COLUMNS)

    by_model: dict[str, list[float]] = {}
    for (_, model), score in scores.items():
        by_model.setdefault(model, []).append(score)
    models = sorted(by_model, key=lambda m: -sum(by_model[m]) / len(by_model[m]))

    rows = []
    displayed_sd: dict[tuple[int, str], tuple[float, int]] = {}
    podiums: dict[int, list[str]] = {}
    families = {str(t.get("category", "")) for t in scoped.values()}
    areas = {str(t.get("therapeutic_area", "")) for t in scoped.values()}
    for task_id, task in sorted(scoped.items()):
        row = {"Task": _task_cell(task)}
        if len(families) > 1:
            row["Family"] = label(str(task.get("category", "")))
        if len(areas) > 1:
            row["Area"] = str(task.get("therapeutic_area", ""))
        row["Metric"] = metric_label(str(task.get("metric", "")))
        present = {m: scores[(task_id, m)] for m in models if (task_id, m) in scores}
        for model in models:
            row[model] = _round(present.get(model))
            if (task_id, model) in repeat_sd:
                displayed_sd[(len(rows), model)] = repeat_sd[(task_id, model)]
        finite = [m for m in present if math.isfinite(present[m])]
        podium = sorted(finite, key=present.get, reverse=True)[:PODIUM_SIZE]
        row["Best"] = podium[0] if podium else None
        podiums[len(rows)] = podium
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["repeat_standard_deviations"] = displayed_sd
    table.attrs["podiums"] = podiums
    table.attrs["best_of"] = best_of
    return table


TASK_COLUMNS = [
    "Task",
    "Predicts",
    "Family",
    "Area",
    "Modality",
    "Disease",
    "Tissue",
    "Patients",
    "Metric",
]


def tasks_table(tasks: list[dict]) -> pd.DataFrame:
    """Builds the Tasks page table. Provenance is never a column.

    Parameters
    ----------
    tasks : list[dict]
        Registry tasks.

    Returns
    -------
    pd.DataFrame
        One row per task, sorted by task id, with ``TASK_COLUMNS`` as columns.
    """
    if not tasks:
        return pd.DataFrame(columns=TASK_COLUMNS)
    rows = []
    for task in sorted(tasks, key=lambda t: str(t.get("task_id", ""))):
        rows.append(
            {
                "Task": _task_cell(task),
                "Predicts": str(task.get("description") or ""),
                "Family": label(str(task.get("category", ""))),
                "Area": str(task.get("therapeutic_area", "")),
                "Modality": modality_label(str(task.get("modality", ""))),
                "Disease": ", ".join(str(d) for d in task.get("diseases") or []),
                "Tissue": str(task.get("tissue", "")),
                "Patients": task.get("n_subjects") or task.get("n_samples"),
                "Metric": metric_label(str(task.get("metric", ""))),
            }
        )
    return pd.DataFrame(rows, columns=TASK_COLUMNS)


REPOSITORY_OF_PREFIX = {"GSE": "NCBI GEO", "E-MTAB": "EMBL-EBI ArrayExpress"}


def source_repositories(tasks: list[dict]) -> list[str]:
    """Lists the public archives the cohorts come from, never the accessions.

    An accession like ``GSE000000`` would let anyone download the study and
    recover the labels. The registry's ``license`` field stays out too: one
    unvalidated line per dataset, and some cohorts pool three studies under it.

    Parameters
    ----------
    tasks : list[dict]
        Registry tasks, each optionally carrying a ``sources`` list.

    Returns
    -------
    list[str]
        Archive names, sorted.
    """
    repositories: set[str] = set()
    for task in tasks:
        for source in task.get("sources") or []:
            for prefix, repository in REPOSITORY_OF_PREFIX.items():
                if str(source).upper().startswith(prefix):
                    repositories.add(repository)
    return sorted(repositories)
