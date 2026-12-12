"""The daily NSE results feed for the earnings swing sleeve (E1).

Every run asks NSE for the results filings and results board meetings of
the last LOOKBACK_DAYS, merges them into a calendar kept in the sleeve's
folder (results_calendar.csv, committed with the rest of its state), and
hands the whole calendar to the signal engine. The requests, parsing and
dating rules are the research's own (nsebot/research/earnings_lab.py),
imported rather than copied, so the live sleeve dates results exactly as
the backtests did.

NSE does not answer every machine. A refused or failed request never
raises: refresh() returns the calendar it has and says the refresh failed,
and the caller decides what to do (the swing command waits for a later
scheduled run, and on the last one opens no earnings trades that day).
"""

import logging
import os
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

CACHE = 'results_calendar.csv'
LOOKBACK_DAYS = 45                   # covers the 20-day season rule with room to spare
KEEP_DAYS = 400                      # older records are dropped from the cache
COLUMNS = ['symbol', 'isin', 'when', 'source']


@dataclass
class FeedStatus:
    ok: bool                         # every request for the window answered
    detail: str
    added: int = 0                   # records new to the cache this run
    latest: object = None            # newest record's timestamp, or None


def load(path):
    """The cached calendar, or an empty one."""
    try:
        df = pd.read_csv(path, dtype={'symbol': str, 'isin': str, 'source': str}, keep_default_na=False)
        df['when'] = pd.to_datetime(df['when'])
        return df[COLUMNS]
    except (OSError, KeyError, ValueError):
        return pd.DataFrame({c: pd.Series(dtype='datetime64[ns]' if c == 'when' else str) for c in COLUMNS})


def refresh(folder, today, get=None, lookback_days=LOOKBACK_DAYS, pause=0.5, retry_wait=20.0):
    """(calendar, FeedStatus). Never raises."""
    from .research.earnings_lab import fetch_calendar

    path = os.path.join(folder, CACHE)
    old = load(path)
    today = pd.Timestamp(today).normalize()
    start = today - pd.Timedelta(days=lookback_days)
    try:
        new, failed = fetch_calendar(start, today, get=get, pause=pause, retry_wait=retry_wait, give_up=4)
    except Exception as e:                       # belt and braces: the fetch already swallows HTTP errors
        logger.warning(f'results feed failed: {type(e).__name__}: {e}')
        new, failed = pd.DataFrame(columns=COLUMNS), [('all', 'error')]
    before = len(old)
    cal = pd.concat([old, new[COLUMNS] if len(new) else None], ignore_index=True)
    cal = cal.drop_duplicates(subset=COLUMNS).sort_values('when').reset_index(drop=True)
    cal = cal[cal['when'] >= today - pd.Timedelta(days=KEEP_DAYS)].reset_index(drop=True)
    added = max(len(cal) - before, 0)
    try:
        os.makedirs(folder, exist_ok=True)
        cal.to_csv(path, index=False)
    except OSError as e:
        logger.warning(f'results calendar not saved: {e}')
    latest = cal['when'].max() if len(cal) else None
    if failed:
        detail = f'NSE refused or failed {len(failed)} request(s) for {start.date()} to {today.date()}'
    else:
        detail = f'{len(new)} records for {start.date()} to {today.date()}, {added} new'
    return cal, FeedStatus(ok=not failed, detail=detail, added=added, latest=latest)
