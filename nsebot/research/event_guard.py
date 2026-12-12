"""Event guard — does pausing new swing buys around the Budget help?

    python -m nsebot.research.event_guard --out research_results

PRE-REGISTERED. Written and committed before this run.

THE QUESTION. The owner asked whether swing should stand aside around
market-wide scheduled events. The dates are known in advance, so a rule
built on them uses no hindsight. Events (EVENTS below, every one since
2014): each Union Budget, interim budgets and the weekend special sessions
included, and each general-election result day. RBI policy days are left
out: no complete, checkable list of meeting dates was found (sources list
only the days the rate changed), and testing only those would pick events
by their outcome.

THE RULE.
  EV2  no new swing buy fills on the event session or the session before
       it (signals at the close of the two sessions before are dropped).
  EV5  sensitivity: no fills in the five sessions up to and including the
       event session.
Open positions are untouched. Applied to the earnings book selected in
round 18 (leaders top 30%, EAR >= 4%, 10 slots, stop 15%, hold 40, no
market filter), ₹50k each window, same costs, same three windows as the
book outlook: Jun 2014 - Jun 2017, Jul 2017 - Jun 2022, Jul 2022 - Dec 2026.

DECISION, fixed now: EV2 goes into the live earnings sleeve only if,
summed over the three windows, the book with EV2 nets at least what the
book without it nets, and its drawdown is no deeper in any window. That
judges it as insurance: kept if it costs nothing. Stated now: about 19
events touch only a handful of trades, so no result here is statistically
meaningful either way.

ALSO REPORTED: how the equal-weight market moved on event sessions and
the five after, against an ordinary session.
"""

import argparse
import logging
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import book_outlook as O
from . import earnings_book as B
from . import earnings_lab as E
from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3

logger = logging.getLogger(__name__)

# Union Budgets (interim marked), and general-election results.
EVENTS = [
    ('2014-02-17', 'Interim Budget 2014-15'), ('2014-05-16', 'election results 2014'),
    ('2014-07-10', 'Budget 2014-15'), ('2015-02-28', 'Budget 2015-16 (Saturday session)'),
    ('2016-02-29', 'Budget 2016-17'), ('2017-02-01', 'Budget 2017-18'), ('2018-02-01', 'Budget 2018-19'),
    ('2019-02-01', 'Interim Budget 2019-20'), ('2019-05-23', 'election results 2019'),
    ('2019-07-05', 'Budget 2019-20'), ('2020-02-01', 'Budget 2020-21 (Saturday session)'),
    ('2021-02-01', 'Budget 2021-22'), ('2022-02-01', 'Budget 2022-23'), ('2023-02-01', 'Budget 2023-24'),
    ('2024-02-01', 'Interim Budget 2024-25'), ('2024-06-04', 'election results 2024'),
    ('2024-07-23', 'Budget 2024-25'), ('2025-02-01', 'Budget 2025-26 (Saturday session)'),
    ('2026-02-01', 'Budget 2026-27 (Sunday session)'),
]
RULES = {'EV2': 2, 'EV5': 5}


def event_sessions(dates):
    """Session index of each event: the event day itself if it traded, else the next session."""
    d = pd.DatetimeIndex(dates)
    out = []
    for day, name in EVENTS:
        i = int(d.searchsorted(pd.Timestamp(day)))
        if 0 < i < len(d):
            out.append((i, name, d[i]))
    return out


def guard(dates, k):
    """Boolean gate over sessions: False at the close of session t when a buy
    there would fill (at t+1) within the k sessions up to and including an event."""
    g = np.ones(len(dates), dtype=bool)
    for e, _, _ in event_sessions(dates):
        for fill in range(e - k + 1, e + 1):
            t = fill - 1
            if 0 <= t < len(g):
                g[t] = False
    return g


def evaluate(F, et, a, b, split, exclude, gate=None):
    sig, stop, order = B.signals(F, et, O.PICK)
    X = SimpleNamespace(F=F, ema={}, sma={5: None})
    ex = L3.Exit3(f'HOLD{O.PICK.hold}', 'HOLD', max_hold=O.PICK.hold)
    curve, trades = L3.simulate(X, sig, stop, order, ex, a, b, gate=gate, exclude=exclude, risk=O.PICK.risk,
                                slots=O.PICK.slots, cap=O.PICK.cap)
    return curve, trades, L3.measure(F, curve, trades, None, split)


def blocked(trades, dates, k):
    """Baseline trades whose entry fill falls in a guarded stretch."""
    if not len(trades):
        return trades
    d = pd.DatetimeIndex(dates)
    days = set()
    for e, _, _ in event_sessions(dates):
        days.update(d[max(e - k + 1, 0):e + 1])
    return trades[pd.to_datetime(trades['entry_time']).isin(days)]


def market_moves(F, a, b):
    """Equal-weight market returns on event sessions and the five after, against every session."""
    m = F.market.to_numpy()
    r = m[1:] / m[:-1] - 1
    r = np.concatenate([[np.nan], r])
    rows = []
    for e, name, day in event_sessions(F.dates):
        if a < e <= b:
            nxt = m[min(e + 5, b)] / m[e] - 1
            rows.append({'day': day, 'name': name, 'r0': float(r[e]), 'r5': float(nxt)})
    base = r[a + 1:b + 1]
    return rows, float(np.nanmedian(np.abs(base))), float(np.nanmean(np.abs(base)))


def window(F, ev, isins, a, b, split, label):
    es = E.event_sessions(F, ev, isins)
    es = es[es['t0'] + 1 <= b]
    et = E.ear_table(F, es)
    cov = E.coverage(F, es, a, b)
    share = float(np.nanmean([r['share'] for r in cov])) if cov else 0.0
    out = {'label': label, 'd0': F.dates[a], 'd1': F.dates[b], 'share': share, 'runs': {}}
    out['moves'], out['abs_med'], out['abs_mean'] = market_moves(F, a, b)
    if share < E.MIN_EVENT_COVERAGE:
        return out
    excl = L3.exclusion(L1.momentum_book(F, L3.MOM_CAPITAL, a)[1])
    base = evaluate(F, et, a, b, split, excl)
    out['runs']['none'] = base
    for name, k in RULES.items():
        out['runs'][name] = evaluate(F, et, a, b, split, excl, gate=guard(F.dates, k))
        out[f'blocked_{name}'] = blocked(base[1], F.dates, k)
    return out


def run(out_dir, fetch=None, get_list=None, calendar=None, isins=None, probe=None, prior=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    if calendar is None:
        got = B.calendar_now(today, probe, prior)
        if got is None:
            md = '# Event guard — VOID\n\nNo results calendar: NSE refused and none was saved. Nothing was measured.\n'
            _save(out_dir, md)
            return md
        ev, failed, cal_note = got
    else:
        (ev, failed), cal_note = calendar(), 'supplied'
    end = (today + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: E.current_list(out_dir)))()
    listed = list(dict.fromkeys(listed))
    isins = E.isin_map() if isins is None else isins
    raw = L1.patient(fetch, listed, B.EARLY_FETCH, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], B.EARLY_FETCH, end)[INDEX_SYMBOL]
    price_cov = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    if price_cov < L3.MIN_COVERAGE:
        md = (f'# Event guard — VOID\n\nOnly {price_cov:.1%} of {len(listed)} symbols returned prices. '
              'Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md)
        return md

    def since(day):
        day = pd.Timestamp(day)
        return ({k: d[pd.to_datetime(d['datetime']) >= day].reset_index(drop=True) for k, d in raw.items()},
                index_df[pd.to_datetime(index_df['datetime']) >= day].reset_index(drop=True))

    parts = []
    G = B.build_upto(*since(B.EARLY_FETCH), B.EARLY_END, B.EARLY_FROM)
    parts.append(window(G, ev, isins, G.start, G.end, B.EARLY_HALF, 'early'))
    del G
    F = L1.build(*since(B.FETCH_START))
    parts.append(window(F, ev, isins, F.start, F.end, L1.HALF, 'mid'))
    del F
    H = HO.build(*since(HO.FETCH_FROM))
    i, j = HO.window(H)
    parts.append(window(H, ev, isins, i, j, L3.MID, 'late'))
    del H
    head = {'note': note, 'price_cov': price_cov, 'n_listed': len(listed), 'cal_note': cal_note, 'failed': failed}
    md = report(head, parts)
    _save(out_dir, md)
    return md


def decide(parts):
    """(adopt EV2?, why) by the rule fixed in the docstring."""
    judged = [p for p in parts if p['runs']]
    if not judged:
        return False, 'no window could be measured'
    net0 = sum(p['runs']['none'][2]['net'] for p in judged)
    net2 = sum(p['runs']['EV2'][2]['net'] for p in judged)
    deeper = [p['label'] for p in judged
              if p['runs']['EV2'][2]['c_maxdd'] < p['runs']['none'][2]['c_maxdd'] - 1e-9]
    ok = net2 >= net0 and not deeper
    why = f'net with EV2 ₹{net2:+,.0f} vs without ₹{net0:+,.0f}' + (
        f'; drawdown deeper in {", ".join(deeper)}' if deeper else '; drawdown no deeper in any window')
    return ok, why


def report(head, parts):
    md = ['# Event guard — pausing new swing buys around the Budget and election results', '',
          f"Pre-registered (module docstring, committed before this run). List: {head['note']}; "
          f"{head['price_cov']:.1%} of {head['n_listed']} symbols returned prices. Results calendar: "
          f"{head['cal_note']}; {len(head['failed'])} month-requests failed. Book: {O.PICK.label}, ₹50k.", '',
          '## The earnings book with and without the guard', '',
          '| window | rule | trades | win | net / trade | net ₹ | CAGR | max DD | 6m median | 6m worst 10% |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for p in parts:
        span = f"{p['d0'].date()} – {p['d1'].date()}"
        if not p['runs']:
            md.append(f'| {span} | VOID (results not dated) | | | | | | | | |')
            continue
        for name in ('none', *RULES):
            _, t, m = p['runs'][name]
            md.append(f"| {span} | {name} | {L3._n(m['n'])} | {L3._w(m['win'])} | {L3._pp(m['mean'])} | "
                      f"{m['net']:+,.0f} | {L3._p(m['c_cagr'])} | {L3._p(m['c_maxdd'])} | {L3._p(m['r126_med'])} | "
                      f"{L3._p(m['r126_p10'])} |")
    md += ['', '**Trades the guard would have stopped (in the book without it):**', '',
           '| window | rule | trades | their net ₹ | their net / trade |', '|---|---|---|---|---|']
    for p in parts:
        for name in RULES:
            t = p.get(f'blocked_{name}')
            if t is None:
                continue
            md.append(f"| {p['d0'].date()} – {p['d1'].date()} | {name} | {len(t)} | "
                      f"{t['net_pnl'].sum() if len(t) else 0:+,.0f} | "
                      f"{L3._pp(t['net_ret'].mean()) if len(t) else '—'} |")
    ok, why = decide(parts)
    md += ['', f"**Decision (fixed before the run): {'adopt EV2' if ok else 'do not adopt EV2'}** — {why}.", '',
           '## How the market moved on the event days', '',
           '| session | event | market that day | next 5 sessions |', '|---|---|---|---|']
    for p in parts:
        md += [f"| {r['day'].date()} | {r['name']} | {L3._pp(r['r0'])} | {L3._pp(r['r5'])} |" for r in p['moves']]
    allr = [r for p in parts for r in p['moves']]
    if allr:
        a0 = np.array([abs(r['r0']) for r in allr])
        med = float(np.median([p['abs_med'] for p in parts]))
        md += ['', f'Equal-weight market of eligible NSE names. Median size of the move on event days '
                   f'{np.median(a0) * 100:.2f}%, against {med * 100:.2f}% on an ordinary session; average '
                   f"direction {np.mean([r['r0'] for r in allr]) * 100:+.2f}% on the day and "
                   f"{np.mean([r['r5'] for r in allr]) * 100:+.2f}% over the next five."]
    return '\n'.join(md)


def _save(out_dir, md):
    with open(os.path.join(out_dir, 'EVENT_GUARD.md'), 'w') as fh:
        fh.write(md + '\n')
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
