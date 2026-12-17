"""The weekly update of the boards, on Sunday at 23:59, Paris time.

The Space scores a submission at once, but its reply gives only its scores on the
public tasks, and a board shows only the rows submitted before the latest update.

An account submits under ``NAMES_PER_WEEK`` model names a week at most. A name it
already used this week does not count again, so a mistake can be fixed. A name from
an earlier week counts again. The ``+ HVG`` entries never count, and neither do
our own reference baselines (``is_baseline``).
"""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from results import MODEL_NAME, split_hvg_name
from submit_api import account_rows, stamp

UPDATE_ZONE = ZoneInfo("Europe/Paris")
UPDATE_WEEKDAY = 6
UPDATE_TIME = time(23, 59)
WEEK = timedelta(days=7)
NAMES_PER_WEEK = 4


def last_update(now: datetime) -> datetime:
    """The latest update at or before ``now``."""
    local = now.astimezone(UPDATE_ZONE)
    day = local.date() - timedelta(days=(local.weekday() - UPDATE_WEEKDAY) % 7)
    if datetime.combine(day, UPDATE_TIME, UPDATE_ZONE) > local:
        day -= WEEK
    return datetime.combine(day, UPDATE_TIME, UPDATE_ZONE)


def next_update(now: datetime) -> datetime:
    """The first update after ``now``."""
    return datetime.combine(last_update(now).date() + WEEK, UPDATE_TIME, UPDATE_ZONE)


def shown_rows(df: pd.DataFrame, update: datetime) -> pd.DataFrame:
    """The rows submitted before ``update``, the only ones a board shows."""
    return df[df["submitted_at"].astype(str) < stamp(update)]


def names_this_week(df: pd.DataFrame, owner: str, now: datetime) -> list[str]:
    """The model names ``owner`` submitted since the latest update, in order."""
    week = account_rows(df, owner, last_update(now))
    names = (split_hvg_name(str(name))[0] for name in week[MODEL_NAME])
    return list(dict.fromkeys(names))


def day_label(moment: datetime) -> str:
    """The day of ``moment`` in Paris, as ``Sun 21 Dec``."""
    local = moment.astimezone(UPDATE_ZONE)
    return f"{local:%a} {local.day} {local:%b}"


def update_label(moment: datetime) -> str:
    """An update, as ``Sun 21 Dec, 23:59 (Paris time)``."""
    local = moment.astimezone(UPDATE_ZONE)
    return f"{day_label(local)}, {local:%H:%M} (Paris time)"
