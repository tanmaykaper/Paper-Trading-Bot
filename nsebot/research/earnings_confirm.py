"""Earnings confirmation — does the leaders' post-results drift hold after Jun 2022?

    python -m nsebot.research.earnings_confirm --out research_results

PRE-REGISTERED. Written and committed before this run.

WHAT DISCOVERY SHOWED (earnings_lab, run 48844233968, Jul 2017 - Jun 2022,
21,609 dated results). Among leaders (top 30% by 12-1 momentum on day 1),
results with a two-session excess reaction (EAR) of +8% or more were
followed by +6.85% over the equal-weight market in the 40 sessions after
the day-2 open (145 events, t 3.81 clustered by date). Every other bucket
was within about 2 points of zero over 40 sessions, apart from the
reactions under -8%, which kept falling. The
trading version (EAR >= 8%, leaders, 40-session hold, L1's stop and book)
made +7.67% net a trade, t 2.15, both halves positive, but on 69 trades,
under the 100 that rule R1 needs, so the study selected nothing.

ONE HYPOTHESIS, tested once on Jul 2022 to the latest bar with the same
code (earnings_lab's calendar, dating, EAR and event study; nothing
re-chosen):
  H. Leaders' results with EAR >= +8% beat the equal-weight market over the
     40 sessions after the day-2 open.
  PASS needs all three: mean excess > 0 with t >= 2.0 (clustered by date);
  mean > 0 before 1 Jul 2024 and from it; >= 60 events. Otherwise FAIL.
Holdout use stated now: this window has been looked at for L1 and round 3's
VCP; no earnings result on it has been seen.

REPORTED, NOT A TEST: every EAR bucket on the window; the trading version
(EAR >= 8%, leaders, hold 40, L1's stop, ₹50,000 sleeve at 1% risk) with
its exits, years and the short-run comparison against the ₹1.5L momentum
book. It failed R1 in discovery, so whatever it shows here cannot make it a
selected design; a PASS on H says the effect is real, and what to build on
it is a separate, new test.
"""

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

from . import earnings_lab as E
from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3

logger = logging.getLogger(__name__)

THETA, LEADER, HORIZON = 0.08, 0.70, 40
MIN_T, MIN_EVENTS = 2.0, 60
TRADE = E.ESpec(theta=THETA, leader=LEADER, hold=HORIZON)


def h_mask(F, et):
    mask = np.zeros(F.c.shape, dtype=bool)
    sel = et[et['ear'] >= THETA]
    t, j = sel['t1'].to_numpy(), sel['j'].to_numpy()
    ok = F.elig[t, j] & (np.nan_to_num(F.pct[t, j], nan=0.0) >= LEADER)
    mask[t[ok], j[ok]] = True
    return mask


def judge(full, first, second):
    mean, t, n = full[HORIZON]
    ok = (L3._ok(mean) and mean > 0 and L3._ok(t) and t >= MIN_T and n >= MIN_EVENTS
          and L3._ok(first[HORIZON][0]) and first[HORIZON][0] > 0
          and L3._ok(second[HORIZON][0]) and second[HORIZON][0] > 0)
    return ok


def run(out_dir, fetch=None, get_list=None, calendar=None, isins=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    end = (today + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: E.current_list(out_dir)))()
    listed = list(dict.fromkeys(listed))
    ev, failed = (calendar or (lambda: E.fetch_calendar(pd.Timestamp(HO.FETCH_FROM), today)))()
    isins = E.isin_map() if isins is None else isins
    logger.info(f'{len(ev)} calendar records; {len(failed)} month-requests failed; fetching {len(listed)} symbols')
    raw = L1.patient(fetch, listed, HO.FETCH_FROM, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], HO.FETCH_FROM, end)[INDEX_SYMBOL]
    price_cov = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    if price_cov < L3.MIN_COVERAGE:
        md = (f'# Earnings confirmation — VOID\n\nOnly {price_cov:.1%} of {len(listed)} listed symbols returned '
              f'price data (needs {L3.MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, None)
        return md
    G = HO.build(raw, index_df)
    i, j = HO.window(G)
    es = E.event_sessions(G, ev, isins)
    et = E.ear_table(G, es)
    cov = E.coverage(G, es, i, j)
    mean_share = float(np.nanmean([r['share'] for r in cov])) if cov else 0.0
    head = (f'List: {note}; {price_cov:.1%} of {len(listed)} symbols returned prices. Calendar: {len(ev):,} NSE '
            f'records, {len(failed)} month-requests failed. Window {G.dates[i].date()} to {G.dates[j].date()}, '
            f'{len(G.symbols)} names.')
    if mean_share < E.MIN_EVENT_COVERAGE:
        md = '\n'.join(['# Earnings confirmation — VOID', '', head, ''] + E._cov_table(cov)
                       + ['', f'Mean yearly share {mean_share:.0%} (needs {E.MIN_EVENT_COVERAGE:.0%}). H was not tested.'])
        _save(out_dir, md, None)
        return md

    fw = L3.forward(G)
    mask = h_mask(G, et)
    mid = int(G.dates.searchsorted(L3.MID))
    full, first, second = (L3.event_row(fw, mask, i, j + 1), L3.event_row(fw, mask, i, mid),
                           L3.event_row(fw, mask, mid, j + 1))
    passed = judge(full, first, second)
    buckets = E.event_study(G, et, i, j)

    mom15, _ = L1.momentum_book(G, L3.BOOK, i)
    mom10, held = L1.momentum_book(G, L3.MOM_CAPITAL, i)
    curve, trades, m = E.evaluate(G, et, TRADE, i, j, L3.MID, L3.exclusion(held))
    m['failed'] = L3.rules(m)
    conf = {'G': G, 'i': i, 'j': j, 'curve': curve, 'trades': trades, 'm': m, 'mom15': mom15, 'mom10': mom10}

    md = ['# Earnings confirmation — the leaders\' post-results drift after Jun 2022', '',
          'Pre-registered (module docstring, committed before this run). ' + head, '',
          f"## H · Leaders' results with EAR ≥ +{THETA * 100:g}%: excess over the market, {HORIZON} sessions", '',
          f"**{'PASS' if passed else 'FAIL'}** (needs mean > 0 with t ≥ {MIN_T}, both halves > 0, "
          f"≥ {MIN_EVENTS} events).", '',
          '| period | events | 5d | 10d | 20d | 40d | t 40d |', '|---|---|---|---|---|---|---|']
    for name, e in ((f'{G.dates[i].date()} to {G.dates[j].date()}', full), (f'before {L3.MID.date()}', first),
                    (f'from {L3.MID.date()}', second)):
        md.append(f"| {name} | {e[HORIZON][2]:,} | " + ' | '.join(L3._pp(e[k][0]) for k in L3.HORIZONS)
                  + f" | {L3._f(e[HORIZON][1])} |")
    md += ['', 'Discovery (run 48844233968): 145 events, +6.85% at 40 sessions, t 3.81.', '',
           '## Every bucket on the window (reported, not tested)', '',
           '| universe | EAR | events | 5d | 10d | 20d | 40d | t 20d | t 40d |', '|---|---|---|---|---|---|---|---|---|']
    for who, lo, hi, e in buckets:
        rng = (f'< {hi * 100:+g}%' if not np.isfinite(lo) else f'≥ {lo * 100:+g}%' if not np.isfinite(hi)
               else f'{lo * 100:+g}% to {hi * 100:+g}%')
        md.append(f"| {who} | {rng} | {e[20][2]:,} | " + ' | '.join(L3._pp(e[k][0]) for k in L3.HORIZONS)
                  + f" | {L3._f(e[20][1])} | {L3._f(e[40][1])} |")
    md += ['', '## The trading version on the window (reported, not selectable)', '']
    md += L3.confirmation(TRADE.label, conf, '###')
    md += ['', 'Calendar coverage on the window:', ''] + E._cov_table(cov)
    text = '\n'.join(md)
    _save(out_dir, text, conf)
    return text


def _save(out_dir, md, conf):
    with open(os.path.join(out_dir, 'EARNINGS_CONFIRM.md'), 'w') as fh:
        fh.write(md + '\n')
    if conf is not None:
        try:
            conf['trades'].to_csv(os.path.join(out_dir, 'earnings_confirm_trades.csv'), index=False)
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
