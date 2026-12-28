"""Earnings lab — post-results drift on NSE, dated by the exchange itself.

    python -m nsebot.research.earnings_lab --out research_results

PRE-REGISTERED. Written and committed before this run.

WHY. Rounds 1-4 (101 swing designs) found one short-horizon edge on NSE,
the strongest stocks, and no price pattern that adds to it. The one
documented short-horizon effect that rests on NEW information rather than
on price history is post-earnings drift: a stock the market re-prices
sharply on its results keeps drifting the same way for weeks. Measured by
the price reaction itself (the earnings-announcement return, EAR; Brandt,
Kishore, Santa-Clara and Venkatachalam 2008), the drift captures what the
market made of revenue, margins and guidance, not only EPS. Round 3's
episodic pivot (any 8% gap on volume) lost, but most of those gaps were not
results: this test uses only results days.

DATES (no look-ahead). NSE's own records, month by month (earnings_probe,
run 48841687823, showed both reachable from the research runner):
  * results filings (/api/corporates-financial-results): the second NSE
    disseminated each filing. Before 15:30 IST that session is day 0;
    at or after 15:30, the next session is
  * board meetings called to approve results (/api/corporate-board-
    meetings, purpose or description mentioning results): day 0 is the
    first session on or after the meeting date. Used only where no filing
    lies within 20 days (NSE's results listing thins out from 2025, when
    integrated filing began)
A company's events within 20 days of its previous one are the same
results season and are dropped. Events map to today's symbols by symbol,
then by ISIN through today's NSE list.

DATES SINCE 28 DEC 2026 (added after the study; SWING_REVIVAL.md section
14). The runs above dated results by the filings list, which is often a
session late, and from 2025 mostly by the meeting, usually a session early.
fetch_calendar now also reads the companies' own results announcements and
the Integrated Filing list, and the earliest timestamp of a season counts.

THE SIGNAL. EAR = close(day 1) / close(day -1) - 1 minus the equal-weight
market over the same two sessions: it spans day 0 and day 1, so it holds
the whole reaction whether results came before, during or after market
hours. Decided at day 1's close; bought at day 2's open. Never earlier.

GRID (12): EAR >= {4%, 8%} x universe {every liquid name; leaders only,
top 30% by 12-1 momentum on day 1} x hold {10, 20, 40 sessions}; all with
the market filter F1 and L1's stop (2.5 x ATR under day 1's close, 2.5%-10%
away). Several signals on one day are taken in order of EAR. Book exactly
rounds 1-3's: ₹50,000 sleeve, 1% of equity at risk a trade, at most 30% in
one name, 5 slots, the 0.15R cost gate, Zerodha CNC charges, 5 bps a side,
momentum's names excluded, locked bars do not fill.

SELECTION on discovery only (Jul 2017 - Jun 2022), rounds 1-4's rule:
R1 >= 100 trades, >= 30 each half (split 1 Jan 2020); R2 mean net a trade
> 0, t >= 2; R3 both halves positive; R4 > 0 at 15 bps; R5 drawdown
shallower than 25%. Survivors ranked by median rolling 63-session return;
the leader must stay positive in >= 75% of its neighbours (EAR threshold
+-2 points; leader cut top 20% / 40%, or for every-name designs the leaders
filter added; hold one step each way; stop 2.0 / 3.0 ATR). One design or
none.

VOID (nothing selected, nothing confirmed) if the price data covers under
90% of the list, or if in discovery fewer than half of the eligible names
have a dated result in an average year: then the calendar, not the
strategy, would be under test.

CONFIRMATION, the selected design only, Jul 2022 to the latest bar; gate
H1-H5 = R1-R5 split 1 Jul 2024, and the pre-registered short-run question
against the ₹1.5L momentum book. Stated now: that window has been looked
at three times (L1, round 3's VCP, and round 4 never reached it). Momentum
books did well there in 2022-24; this family is not momentum, but a pass
is still weaker evidence than a first look, and the shadow sleeve's forward
record decides.

REPORTED, NOT USED TO CHOOSE: calendar coverage by year and source; the
event study (excess return 5/10/20/40 sessions after the day-2 open, by EAR
bucket, all names and leaders); negative-EAR buckets, which a long-only
book cannot use.
"""

import argparse
import dataclasses
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3
from .phase5 import FETCH_START
from .swing_wf import curve_stats

logger = logging.getLogger(__name__)

NSE_API = 'https://www.nseindia.com/api'
UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'
CAL_FROM = pd.Timestamp('2017-04-01')
CLOSE_IST = (15, 30)
SEASON_DAYS = 20
MIN_EVENT_COVERAGE = 0.50
BUCKETS = ((-np.inf, -0.08), (-0.08, -0.04), (-0.04, 0.0), (0.0, 0.04), (0.04, 0.08), (0.08, np.inf))
RESULT_WORDS = re.compile(r'result', re.I)
# NSE's fixed sentence for a results announcement, unchanged since at least 2017.
ANNOUNCED = re.compile(r'submitted to the exchange,? the .{0,60}?financial results? for the', re.I)
TIMED = ('announcement', 'filing')                  # stamped to the second; a meeting gives only its day
INTEGRATED_FROM = pd.Timestamp('2025-01-01')        # Integrated Filing replaced the quarterly list during 2025
SAVED_LIST = os.path.join(os.path.dirname(__file__), '..', '..', 'state', 'momentum', 'nse_equity_list.json')
RETRY_WAIT_S = 60


@dataclass(frozen=True)
class ESpec:
    theta: float = 0.04
    leader: float = None          # None: every liquid name; else 12-1 percentile floor
    hold: int = 20
    k: float = 2.5

    @property
    def label(self):
        who = 'all names' if self.leader is None else f'leaders top {round((1 - self.leader) * 100)}%'
        return f'EAR ≥ {self.theta * 100:g}% · {who} · hold {self.hold}'


def grid():
    return [ESpec(th, ld, h) for th in (0.04, 0.08) for ld in (None, 0.70) for h in (10, 20, 40)]


def neighbours(s):
    rp = dataclasses.replace
    steps = {10: (5, 15), 20: (15, 30), 40: (30, 50)}[s.hold]
    out = [(f'EAR ≥ {(s.theta - 0.02) * 100:g}%', rp(s, theta=s.theta - 0.02)),
           (f'EAR ≥ {(s.theta + 0.02) * 100:g}%', rp(s, theta=s.theta + 0.02))]
    if s.leader is None:
        out.append(('leaders top 30% only', rp(s, leader=0.70)))
    else:
        out += [('leaders top 20%', rp(s, leader=0.80)), ('leaders top 40%', rp(s, leader=0.60))]
    out += [(f'hold {h}', rp(s, hold=h)) for h in steps]
    out += [('stop 2 ATR', rp(s, k=2.0)), ('stop 3 ATR', rp(s, k=3.0))]
    return out


# ═════════════════════════════════════════════════════════════════════════════
# The results calendar
# ═════════════════════════════════════════════════════════════════════════════
def _session():
    import requests
    s = requests.Session()
    s.headers.update({'User-Agent': UA, 'Accept': 'application/json,text/plain,*/*',
                      'Referer': 'https://www.nseindia.com/'})
    return s


def _get_json(s, url, attempts=3, pause=3.0):
    for i in range(attempts):
        try:
            r = s.get(url, timeout=45)
            if r.status_code == 200:
                return r.json()
        except Exception as e:                      # network or a non-JSON page: retry
            logger.debug(f'  {url}: {e}')
        time.sleep(pause * (i + 1))
    return None


def _when(x):
    for fmt in ('%d-%b-%Y %H:%M:%S', '%d-%b-%Y %H:%M', '%d-%b-%Y'):
        try:
            return pd.to_datetime(str(x).strip(), format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.NaT


def parse_filings(payload):
    rows = []
    for r in _records(payload):
        when = _when(r.get('exchdisstime') or r.get('broadCastDate') or r.get('filingDate'))
        sym = str(r.get('symbol') or '').strip()
        if sym and pd.notna(when):
            rows.append((sym, str(r.get('isin') or '').strip(), when, 'filing'))
    return rows


def parse_integrated(payload):
    """Integrated Filing - Financials, NSE's results list since 2025. A
    revision is not a new result, and carries only the revision's own time."""
    rows = []
    for r in _records(payload):
        when = _when(r.get('broadcast_Date'))
        sym = str(r.get('symbol') or '').strip()
        if sym and pd.notna(when) and str(r.get('type_Sub') or 'Original').strip().lower() == 'original':
            rows.append((sym, '', when, 'filing'))
    return rows


def parse_announcements(payload):
    """The company's own announcement of its results: the first moment they are public."""
    rows = []
    for r in _records(payload):
        when = _when(r.get('exchdisstime'))
        when = _when(r.get('an_dt')) if pd.isna(when) else when      # before mid-2020 only the second is set
        sym = str(r.get('symbol') or '').strip()
        if sym and pd.notna(when) and ANNOUNCED.search(str(r.get('attchmntText') or '')):
            rows.append((sym, str(r.get('sm_isin') or '').strip(), when, 'announcement'))
    return rows


def parse_meetings(payload):
    rows = []
    for r in _records(payload):
        text = f"{r.get('bm_purpose') or ''} {r.get('bm_desc') or ''}"
        when = _when(r.get('bm_date'))
        sym = str(r.get('bm_symbol') or '').strip()
        if sym and pd.notna(when) and RESULT_WORDS.search(text):
            rows.append((sym, str(r.get('sm_isin') or '').strip(), when, 'meeting'))
    return rows


def _records(payload):
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict) and isinstance(payload.get('data'), list):
        return [x for x in payload['data'] if isinstance(x, dict)]
    return []


def fetch_calendar(start, end, get=None, pause=1.0, retry_wait=RETRY_WAIT_S, give_up=None):
    """(events DataFrame [symbol, isin, when, source], month-requests that
    failed). A refused month is asked again once, after a pause. With
    `give_up`, that many refusals in a row end the attempt: the rest count
    as failed rather than each being asked."""
    s = None if get else _session()
    get = get or (lambda url: _get_json(s, url))
    urls = {'filings': NSE_API + '/corporates-financial-results?index=equities&period=Quarterly'
                                 '&from_date={a}&to_date={b}',
            'integrated': NSE_API + '/integrated-filing-results?index=equities&type=Integrated%20Filing-%20Financials'
                                    '&period_ended=all&from_date={a}&to_date={b}&page=1&size=20000',
            'announcements': NSE_API + '/corporate-announcements?index=equities&from_date={a}&to_date={b}',
            'meetings': NSE_API + '/corporate-board-meetings?index=equities&from_date={a}&to_date={b}'}
    parse = {'filings': parse_filings, 'integrated': parse_integrated, 'announcements': parse_announcements,
             'meetings': parse_meetings}
    todo = []
    for m in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq='MS'):
        b = min(m + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        todo += [(m.strftime('%Y-%m'), w, m.strftime('%d-%m-%Y'), b.strftime('%d-%m-%Y')) for w in urls
                 if w != 'integrated' or m >= INTEGRATED_FROM]
    rows, failed = [], []
    for attempt in range(2):
        failed, streak = [], 0
        for k, (month, what, a, b) in enumerate(todo):
            if give_up and streak >= give_up:
                logger.info(f'  {streak} refusals in a row; not asking for the other {len(todo) - k}')
                failed += todo[k:]
                break
            payload = get(urls[what].format(a=a, b=b))
            if payload is None:
                failed.append((month, what, a, b))
                streak += 1
            else:
                rows += parse[what](payload)
                streak = 0
            if pause:
                time.sleep(pause)
        if not failed or attempt == 1:
            break
        logger.info(f'  {len(failed)} month-requests refused; asking again in {retry_wait}s')
        time.sleep(retry_wait)
        todo = failed
    ev = pd.DataFrame(rows, columns=['symbol', 'isin', 'when', 'source']).drop_duplicates()
    return ev, [(month, what) for month, what, _, _ in failed]


def current_list(out_dir, saved=SAVED_LIST, get=None):
    """Today's NSE list; if NSE refuses the runner, the copy the momentum
    engine saved (accepted while under 30 days old)."""
    from ..listing import ListUnavailable, nse_equities
    try:
        return nse_equities(os.path.join(out_dir, 'nse_equity_list.json'), **({'get': get} if get else {}))
    except ListUnavailable as e:
        logger.warning(f'  {e}; using the momentum engine\'s saved list')
        return nse_equities(saved, get=lambda url: None)


def isin_map(get=None):
    """ISIN -> today's NSE symbol, from EQUITY_L ({} if unavailable)."""
    from ..listing import SOURCES, _get_text
    get = get or _get_text
    for url in SOURCES:
        text = get(url)
        if not text:
            continue
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception:
            continue
        df.columns = [str(c).strip().upper() for c in df.columns]
        if 'SYMBOL' in df.columns and 'ISIN NUMBER' in df.columns:
            return {str(i).strip(): str(s).strip() for s, i in zip(df['SYMBOL'], df['ISIN NUMBER'])}
    return {}


def event_sessions(F, ev, isins):
    """(t0 day-0 session, j column, source) for every event that maps to the
    panel; one per company per results season: its earliest announcement or
    filing, or the board meeting's date where neither lies within 20 days."""
    col = {s: j for j, s in enumerate(F.symbols)}
    if len(ev) == 0:
        return pd.DataFrame(columns=['t0', 'j', 'source'])
    ev = ev.copy()
    ev['panel'] = [s if s in col else isins.get(i) for s, i in zip(ev['symbol'], ev['isin'])]
    ev = ev[ev['panel'].isin(col.keys())]
    dates = pd.DatetimeIndex(F.dates).normalize()
    out = []
    for sym, g in ev.groupby('panel'):
        j = col[sym]
        fdays = g.loc[g['source'].isin(TIMED), 'when'].dt.normalize().to_numpy()
        keep = []
        for r in g.sort_values('when').itertuples():
            day = r.when.normalize()
            if r.source == 'meeting' and len(fdays) and \
                    (np.abs((fdays - day.to_datetime64()) / np.timedelta64(1, 'D')) < SEASON_DAYS).any():
                continue
            late = r.source in TIMED and (r.when.hour, r.when.minute) >= CLOSE_IST
            t0 = int(dates.searchsorted(day, side='right' if late else 'left'))
            keep.append((r.when, day, t0, r.source))
        last = None
        for _, day, t0, src in sorted(keep, key=lambda x: x[0]):
            if last is not None and (day - last).days < SEASON_DAYS:
                continue
            last = day
            if 1 <= t0 < len(dates) - 1:
                out.append((t0, j, src))
    return pd.DataFrame(out, columns=['t0', 'j', 'source'])


def ear_table(F, es):
    """Adds t1 (the signal session, day 1) and ear (excess two-session return)."""
    if len(es) == 0:
        return es.assign(t1=pd.Series(dtype=int), ear=pd.Series(dtype=float))
    t0, j = es['t0'].to_numpy(), es['j'].to_numpy()
    m = F.market.to_numpy()
    with np.errstate(invalid='ignore', divide='ignore'):
        ear = (F.c[t0 + 1, j] / F.c[t0 - 1, j] - 1) - (m[t0 + 1] / m[t0 - 1] - 1)
    out = es.assign(t1=t0 + 1, ear=ear)
    return out[np.isfinite(out['ear'])].reset_index(drop=True)


def signals(F, et, s):
    T, N = F.c.shape
    sig = np.zeros((T, N), dtype=bool)
    order = np.full((T, N), -np.inf)
    t, j, e = et['t1'].to_numpy(), et['j'].to_numpy(), et['ear'].to_numpy()
    ok = (e >= s.theta) & F.elig[t, j]
    if s.leader is not None:
        ok &= np.nan_to_num(F.pct[t, j], nan=0.0) >= s.leader
    sig[t[ok], j[ok]] = True
    order[t[ok], j[ok]] = e[ok]
    with np.errstate(invalid='ignore'):
        stop = F.c - np.clip(s.k * F.atr, L1.MIN_STOP * F.c, L1.MAX_STOP * F.c)
    return sig & np.isfinite(stop), stop, order


def evaluate(F, et, s, start, end, split, exclude, stress=True):
    sig, stop, order = signals(F, et, s)
    X = SimpleNamespace(F=F, ema={}, sma={5: None})
    ex = L3.Exit3(f'HOLD{s.hold}', 'HOLD', max_hold=s.hold)
    curve, trades = L3.simulate(X, sig, stop, order, ex, start, end, gate=F.gate, exclude=exclude)
    st = L3.simulate(X, sig, stop, order, ex, start, end, gate=F.gate, exclude=exclude,
                     slip_bps=L3.STRESS_BPS)[1] if stress else None
    return curve, trades, L3.measure(F, curve, trades, st, split)


def coverage(F, es, a, b):
    """Per Jul-Jun year inside [a, b]: eligible names, names with a dated result, events by source."""
    rows = []
    d = pd.DatetimeIndex(F.dates)
    y = d[a].year if d[a].month >= 7 else d[a].year - 1
    while pd.Timestamp(f'{y}-07-01') <= d[b]:
        lo, hi = int(d.searchsorted(pd.Timestamp(f'{y}-07-01'))), int(d.searchsorted(pd.Timestamp(f'{y + 1}-07-01')))
        lo, hi = max(lo, a), min(hi, b + 1)
        names = np.flatnonzero(F.elig[lo:hi].any(axis=0))
        sub = es[(es['t0'] >= lo) & (es['t0'] < hi)]
        have = len(set(sub['j']) & set(names))
        rows.append({'year': f'{y}-{str(y + 1)[2:]}', 'eligible': len(names), 'with_result': have,
                     'share': have / len(names) if len(names) else np.nan, 'events': len(sub),
                     'filing': int(sub['source'].isin(TIMED).sum()), 'meeting': int((sub['source'] == 'meeting').sum())})
        y += 1
    return rows


def event_study(F, et, a, b):
    fw = L3.forward(F)
    out = []
    for who, floor in (('all names', None), ('leaders top 30%', 0.70)):
        for lo, hi in BUCKETS:
            mask = np.zeros(F.c.shape, dtype=bool)
            sel = et[(et['ear'] >= lo) & (et['ear'] < hi)]
            t, j = sel['t1'].to_numpy(), sel['j'].to_numpy()
            ok = F.elig[t, j]
            if floor is not None:
                ok &= np.nan_to_num(F.pct[t, j], nan=0.0) >= floor
            mask[t[ok], j[ok]] = True
            out.append((who, lo, hi, L3.event_row(fw, mask, a, b + 1)))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# The study
# ═════════════════════════════════════════════════════════════════════════════
def run(out_dir, fetch=None, get_list=None, calendar=None, isins=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    end = (today + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: current_list(out_dir)))()
    listed = list(dict.fromkeys(listed))
    logger.info(f'results calendar {CAL_FROM.date()} to {today.date()}')
    ev, failed = (calendar or (lambda: fetch_calendar(CAL_FROM, today)))()
    isins = isin_map() if isins is None else isins
    try:
        ev.to_csv(os.path.join(out_dir, 'results_calendar.csv'), index=False)
    except OSError as e:
        logger.warning(f'calendar not written: {e}')
    logger.info(f'  {len(ev)} records ({ev["source"].isin(TIMED).sum() if len(ev) else 0} timed); '
                f'{len(failed)} month-requests failed')
    logger.info(f'fetching {len(listed)} symbols, {FETCH_START} to {end}')
    raw = L1.patient(fetch, listed, FETCH_START, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], FETCH_START, end)[INDEX_SYMBOL]
    price_cov = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    head = {'note': note, 'price_cov': price_cov, 'n_listed': len(listed), 'n_cal': len(ev), 'failed': failed}
    if price_cov < L3.MIN_COVERAGE:
        md = (f'# Earnings lab — VOID\n\nOnly {price_cov:.1%} of {len(listed)} listed symbols returned price data '
              f'(needs {L3.MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, None)
        return md

    F = L1.build(raw, index_df)
    assert F.dates[-1] <= L1.DISCOVERY_END, 'holdout data leaked into discovery'
    a, b = F.start, F.end
    es = event_sessions(F, ev, isins)
    es = es[es['t0'] + 1 <= b]
    et = ear_table(F, es)
    cov = coverage(F, es, a, b)
    mean_share = float(np.nanmean([r['share'] for r in cov])) if cov else 0.0
    disc = dict(head, n_sym=len(F.symbols), d0=F.dates[a], d1=F.dates[b], cov=cov, mean_share=mean_share,
                n_events=len(et))
    if mean_share < MIN_EVENT_COVERAGE:
        md = report(dict(disc, void=True), None)
        _save(out_dir, md, None)
        return md

    logger.info(f'discovery: {len(et)} dated results on {len(F.symbols)} names; mean yearly coverage {mean_share:.0%}')
    _, held = L1.momentum_book(F, L3.MOM_CAPITAL, a)
    mom15, _ = L1.momentum_book(F, L3.BOOK, a)
    excl = L3.exclusion(held)
    disc['events'] = event_study(F, et, a, b)
    rows = []
    for s in grid():
        logger.info(f'  {s.label}')
        _, _, m = evaluate(F, et, s, a, b, L1.HALF, excl)
        m['failed'] = L3.rules(m)
        rows.append({'s': s, 'm': m})
    survivors = sorted([x for x in rows if not x['m']['failed']], key=lambda x: -L3._z(x['m']['r63_med']))
    tried, pick = [], None
    for x in survivors[:3]:
        nb = [(name, evaluate(F, et, sp, a, b, L1.HALF, excl, stress=False)[2]) for name, sp in neighbours(x['s'])]
        share = float(np.mean([L3._ok(m['mean']) and m['mean'] > 0 for _, m in nb]))
        tried.append((x, nb, share))
        if share >= L3.PLATEAU:
            pick = x
            break
    disc.update(rows=rows, survivors=survivors, tried=tried, pick=pick,
                mom={k: L1.rolling(mom15, k) for k in (21, 63)}, mom_cs=curve_stats(mom15))
    del F, held, excl, et, es

    conf = None
    if pick is not None:
        cut = pd.Timestamp(HO.FETCH_FROM)
        raw = {k: d[pd.to_datetime(d['datetime']) >= cut].reset_index(drop=True) for k, d in raw.items()}
        G = HO.build(raw, index_df[pd.to_datetime(index_df['datetime']) >= cut].reset_index(drop=True))
        i, j = HO.window(G)
        mom15, _ = L1.momentum_book(G, L3.BOOK, i)
        mom10, held2 = L1.momentum_book(G, L3.MOM_CAPITAL, i)
        et2 = ear_table(G, event_sessions(G, ev, isins))
        logger.info(f"confirming {pick['s'].label} on {G.dates[i].date()} to {G.dates[j].date()}")
        curve, trades, m = evaluate(G, et2, pick['s'], i, j, L3.MID, L3.exclusion(held2))
        m['failed'] = L3.rules(m)
        conf = {'G': G, 'i': i, 'j': j, 'curve': curve, 'trades': trades, 'm': m, 'mom15': mom15, 'mom10': mom10,
                'cov': coverage(G, event_sessions(G, ev, isins), i, j)}
    md = report(disc, conf)
    _save(out_dir, md, conf)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def _cov_table(cov):
    md = ['| year (Jul-Jun) | eligible names | with a dated result | share | events | timed by NSE | from meetings |',
          '|---|---|---|---|---|---|---|']
    md += [f"| {r['year']} | {r['eligible']} | {r['with_result']} | {L3._w(r['share'])} | {r['events']:,} | "
           f"{r['filing']:,} | {r['meeting']:,} |" for r in cov]
    return md


def report(d, conf):
    md = ['# Earnings lab — post-results drift on NSE, dated by the exchange', '',
          f"Pre-registered (module docstring, committed before this run). List: {d['note']}; "
          f"{d['price_cov']:.1%} of {d['n_listed']} symbols returned prices. Results calendar: {d['n_cal']:,} NSE "
          f"records, {len(d['failed'])} month-requests failed"
          + (f" ({', '.join(f'{m} {w}' for m, w in d['failed'][:12])}{'…' if len(d['failed']) > 12 else ''})"
             if d['failed'] else '') + '.',
          f"Discovery panel {d['n_sym']} names, {d['d0'].date()} to {d['d1'].date()}. ₹50,000 sleeve, 1% risk a "
          f"trade, Zerodha CNC charges, 5 bps a side.", '', '## A · Calendar coverage (discovery)', '']
    md += _cov_table(d['cov'])
    md += ['', f"Mean yearly share {d['mean_share']:.0%} (needs {MIN_EVENT_COVERAGE:.0%}).", '']
    if d.get('void'):
        md += ['**VOID: too few dated results to test the strategy.** Nothing was selected or confirmed.']
        return '\n'.join(md)
    md += [f"## B · What happens after results (discovery, {d['n_events']:,} dated results)", '',
           'Excess return over the equal-weight market from the day-2 open, per-date mean; t clustered by date.', '',
           '| universe | EAR | events | 5d | 10d | 20d | 40d | t 20d | t 40d |', '|---|---|---|---|---|---|---|---|---|']
    for who, lo, hi, e in d['events']:
        rng = (f'< {hi * 100:+g}%' if not np.isfinite(lo) else f'≥ {lo * 100:+g}%' if not np.isfinite(hi)
               else f'{lo * 100:+g}% to {hi * 100:+g}%')
        md.append(f"| {who} | {rng} | {e[20][2]:,} | " + ' | '.join(L3._pp(e[k][0]) for k in L3.HORIZONS)
                  + f" | {L3._f(e[20][1])} | {L3._f(e[40][1])} |")
    md += ['', '## C · The 12 configurations (discovery)', '', L3.HEAD, '|' + '---|' * 19]
    for x in d['rows']:
        md.append(L3._row(x['s'].label, x['m'], ', '.join(x['m']['failed']) or '**passes**'))
    mm, cs = d['mom'], d['mom_cs']
    md += ['', f"Momentum ₹1.5L on the same window: CAGR {L3._p(cs['cagr'])}, max DD {L3._p(cs['maxdd'])}, "
               f"3-month median {L3._p(mm[63]['med'])}, 3-month p10 {L3._p(mm[63]['p10'])}.", '',
           '## D · Selection (discovery only)', '']
    if not d['survivors']:
        md += ['**No configuration passed R1-R5.** Nothing goes to confirmation.', '']
    else:
        md += [f"{len(d['survivors'])} of {len(d['rows'])} passed R1-R5: "
               + ', '.join(x['s'].label for x in d['survivors']) + '.', '']
        for x, nb, share in d['tried']:
            md += [f"**{x['s'].label}**: neighbours positive {share:.0%} (needs {L3.PLATEAU:.0%})", '',
                   '| neighbour | trades | net / trade | t | net ₹ | half 1 ₹ | half 2 ₹ | max DD | 3m median |',
                   '|---|---|---|---|---|---|---|---|---|']
            md += [f"| {name} | {L3._n(m['n'])} | {L3._pp(m['mean'])} | {L3._f(m['t'])} | {m['net']:+,.0f} | "
                   f"{m['d1']:+,.0f} | {m['d2']:+,.0f} | {L3._p(m['c_maxdd'])} | {L3._p(m['r63_med'])} |"
                   for name, m in nb]
            md.append('')
        md += [f"**Selected: {d['pick']['s'].label}.**" if d['pick'] else
               '**No survivor held across its neighbours.**', '']
    if conf is not None:
        md += L3.confirmation(d['pick']['s'].label, conf, '## E')
        md += ['', 'Calendar coverage on the confirmation window:', ''] + _cov_table(conf['cov'])
    return '\n'.join(md)


def _save(out_dir, md, conf):
    with open(os.path.join(out_dir, 'EARNINGS_LAB.md'), 'w') as fh:
        fh.write(md + '\n')
    if conf is not None:
        try:
            conf['trades'].to_csv(os.path.join(out_dir, 'earnings_lab_confirm_trades.csv'), index=False)
        except OSError as e:
            logger.warning(f'csv not written: {e}')
    step = os.environ.get('GITHUB_STEP_SUMMARY')
    if step:
        with open(step, 'a') as fh:
            fh.write(md + '\n')
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='research_results')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    run(args.out)


if __name__ == '__main__':
    main()
