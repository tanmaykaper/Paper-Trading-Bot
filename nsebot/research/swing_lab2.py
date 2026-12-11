"""Swing lab, round 2 — is the 10-session cap what keeps the leader setups under water?

    python -m nsebot.research.swing_lab2 --out research_results

DISCOVERY ONLY, PRE-REGISTERED. Written and committed after round 1 (run
48792210532, judged) and before any number of this round was seen. Same data
path as round 1: the fetch stops at 30 Jun 2022, companies listed by then,
every array cut there again. Jul 2022 onward stays sealed.

WHAT ROUND 1 FOUND (judged, full data). No configuration passed. The
event study located the only short-horizon drift in 12-1 momentum leaders
(+0.58% over the market per 10 sessions, t 8.7); leader breakouts (LBO),
leader pullbacks (LPB) and leader volatility-contraction breakouts (LVC)
carry it (+0.92%, +0.42%, +0.95% at 10 sessions). As sleeves under the
market filter (F1) they made +0.6% to +1.0% a trade after costs, with t
between 1.1 and 1.6 and a loss in 2017-2019 — the round-trip cost of
0.48-0.54% eats most of a 10-session drift. On the 53%-coverage run (void,
not judged) LPB's neighbours showed the edge growing with the hold: -0.5% a
trade at 5 sessions, 0 at 7, +1.1% at 10. A cost paid once and a drift that
accrues per session predict exactly that. The question here: does a longer
hold turn the leader setups into a robust edge? Anything beyond 10 sessions
breaks the owner's 2-10 session window, so a pass here is a decision for
the owner, never a change made for them.

THE GRID (24 judged configurations; everything else exactly round 1's):
  families   LBO, LPB, LVC (round 1 definitions, leaders = top 10% by 12-1
             momentum)
  filter     F1 only (new entries while the equal-weight eligible index is
             above its 50-session average): it helped every leader family
             in round 1
  exits      TRAIL and HOLD, as round 1, with the time exit at 10, 15, 20 or
             30 sessions (10 repeats round 1, a consistency check)
  book       ₹50,000 sleeve, 5 slots, 1.0% of equity risked per trade, 30%
             cap a name, 0.15R cost gate, Zerodha CNC charges, 5 bps
             slippage, momentum's names excluded, locked bars do not fill
SELECTION RULE (mechanical; round 1's, with the hold among the neighbours):
  R1 >= 100 closed trades, >= 30 in each half (split 1 Jan 2020)
  R2 mean net return per trade > 0 with t >= 2.0
  R3 net P&L > 0 in each half
  R4 mean net return per trade > 0 at 15 bps slippage a side
  R5 sleeve max drawdown shallower than 25%
  Rank survivors by median rolling 63-session sleeve return; the leader
  must keep a positive mean net return per trade in >= 75% of its one-step
  neighbours (leaders top 5%/20%; for LBO the 10/50-session high; volume
  1.0x/2.0x for LBO and LVC; stop 2.0/3.0 x ATR; time exit 5 sessions
  shorter and longer), else the next survivor is tried. One design or none.
  Across both rounds 60 configurations have now been tried on this
  window; a discovery t of 2 is weak evidence and the sealed holdout is the
  test.

REPORTED, NEVER USED TO CHOOSE:
  - the hold curve: each family's mean net return per trade by time exit
  - the selected design at 1.5% risk a trade (the top of the owner's band)
  - THE SHORT-RUN QUESTION: the selected sleeve and the book (momentum B4
    on ₹1,00,000 + the sleeve on ₹50,000) against momentum B4 on
    ₹1,50,000: rolling 21/63/126-session returns (median, 10th percentile,
    share positive), CAGR, max drawdown, Sharpe. Judged only in the
    holdout study.

Limits: round 1's (delisted names missing, today's list cut by listing
date, no sector cap). A 30-session hold is no longer a swing trade by the
owner's definition; it is here to map the curve.
"""

import argparse
import dataclasses
import logging
import os
import sys

import numpy as np
import pandas as pd

from . import swing_lab as L1
from .phase5 import FETCH_START
from .phase5b import MIN_RESOLVED
from .swing_lab import (DISCOVERY_END, HALF, Spec, X_HOLD, X_TRAIL, _f, _n, _ok, _p, _pp, _w, _z,
                        build, dated_list, evaluate, gentle_fetch, measure, momentum_book, patient, rules,
                        signals, simulate)

logger = logging.getLogger(__name__)

FAMILIES = ('LBO', 'LPB', 'LVC')
HOLDS = (10, 15, 20, 30)
RISK_HIGH = 0.015
MOM_CAPITAL, BOOK = 100_000.0, 150_000.0


def exits():
    return [dataclasses.replace(x, max_hold=h, name=f'{x.name} {h}') for x in (X_TRAIL, X_HOLD) for h in HOLDS]


def neighbours(spec, ex):
    out = [(f'leaders top {int(x * 100)}%', dataclasses.replace(spec, lead=x), ex) for x in (0.05, 0.20)]
    if spec.family == 'LBO':
        out += [(f'{n}-session high', dataclasses.replace(spec, lookback=n), ex) for n in (10, 50)]
    if spec.family in ('LBO', 'LVC'):
        out += [(f'volume {v:g}x', dataclasses.replace(spec, rvol=v), ex) for v in (1.0, 2.0)]
    out += [(f'stop {m:g} x ATR', dataclasses.replace(spec, stop_mult=m), ex) for m in (2.0, 3.0)]
    out += [(f'time exit {ex.max_hold + d}', spec, dataclasses.replace(ex, max_hold=ex.max_hold + d))
            for d in (-5, 5)]
    return out


def run(out_dir, fetch=None, get_list=None, primary=None):
    from ..universe import INDEX_SYMBOL, SWING_UNIVERSE

    fetch = fetch or gentle_fetch
    primary = list(primary or SWING_UNIVERSE)
    os.makedirs(out_dir, exist_ok=True)
    end = (DISCOVERY_END + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: dated_list(out_dir)))()
    symbols = list(dict.fromkeys(list(listed) + primary))
    logger.info(f'fetching {len(symbols)} symbols, {FETCH_START} to {end} (discovery only)')
    raw = patient(fetch, symbols, FETCH_START, end)
    index_df = patient(fetch, [INDEX_SYMBOL], FETCH_START, end)[INDEX_SYMBOL]
    resolved = sum(1 for x in listed if x in raw) / max(len(listed), 1)
    F = build(raw, index_df)
    assert F.dates[-1] <= DISCOVERY_END, 'holdout data leaked into discovery'
    logger.info(f'panel {len(F.symbols)} symbols x {len(F.dates)} sessions; simulating from {F.dates[F.start].date()}')

    mom_eq, mom_held = momentum_book(F, MOM_CAPITAL, F.start)
    book_eq, _ = momentum_book(F, BOOK, F.start)
    exclude = np.zeros(mom_held.shape, dtype=np.int8)
    exclude[:] = mom_held > 0
    exclude[:-1] |= (mom_held[1:] > 0)

    grid = []
    for fam in FAMILIES:
        for ex in exits():
            curve, trades, m = evaluate(F, Spec(fam), ex, 'F1', exclude)
            m['failed'] = rules(m)
            grid.append({'label': f'{fam} · {ex.name} · F1', 'spec': Spec(fam), 'exit': ex, 'filt': 'F1',
                         'curve': curve, 'trades': trades, 'm': m})
    survivors = sorted([g for g in grid if not g['m']['failed']], key=lambda g: -_z(g['m']['r63_med']))
    tried, pick = [], None
    for g in survivors[:3]:
        rows = []
        for label, spec, ex in neighbours(g['spec'], g['exit']):
            _, _, m = evaluate(F, spec, ex, 'F1', exclude, stress=False)
            rows.append((label, m))
        share = float(np.mean([_ok(m['mean']) and m['mean'] > 0 for _, m in rows])) if rows else 0.0
        tried.append((g, rows, share))
        if share >= L1.PLATEAU:
            pick = g
            break

    extra = {}
    if pick is not None:
        sig, stop, order = signals(F, pick['spec'])
        hi_curve, hi_trades = simulate(F, sig, stop, order, pick['exit'], F.start, F.end, gate=F.gate,
                                       exclude=exclude, risk=RISK_HIGH)
        extra = {'hi': measure(F, hi_curve, hi_trades), 'hi_curve': hi_curve}
    md = report(F, note, resolved, len(listed), grid, survivors, tried, pick, extra, mom_eq, book_eq)
    _save(out_dir, md, pick)
    return md


def report(F, note, resolved, n_listed, grid, survivors, tried, pick, extra, mom_eq, book_eq):
    d0, d1 = F.dates[F.start].date(), F.dates[F.end].date()
    md = ['# Swing lab, round 2 — longer holds for the leader setups (DISCOVERY ONLY)', '',
          f'**Pre-registered** (module docstring, committed before this run). {note}; {resolved:.0%} of '
          f'{n_listed} returned data. Panel {len(F.symbols)} names, {d0} → {d1}, halves split at {HALF.date()}. '
          'Nothing after 30 Jun 2022 was fetched. Zerodha CNC charges + 5 bps slippage a side on every fill.', '']
    if resolved < MIN_RESOLVED:
        md += [f'**NOT JUDGED: only {resolved:.0%} of listed symbols returned data.**', '']
    head = ('| configuration | trades | win | PF | mean net/trade | t | avg hold | net ₹ | D1 ₹ | D2 ₹ | 15 bps mean | '
            'CAGR | max DD | Sharpe | 1m median | 3m median | 3m p10 | 3m positive | 6m median | failed |')
    md += ['## 1 · The 24 judged configurations (₹50,000 sleeve, market filter on)', '', head, '|' + '---|' * 20]
    md += [L1._row(g['label'], g['m'], ', '.join(g['m']['failed']) or 'passes R1–R5') for g in grid]
    md += ['', '## 2 · The hold curve: mean net return per trade (t) by time exit', '',
           '| family · exit | ' + ' | '.join(f'{h} sessions' for h in HOLDS) + ' |', '|---|' + '---|' * len(HOLDS)]
    for fam in FAMILIES:
        for base in ('TRAIL', 'HOLD'):
            cells = []
            for h in HOLDS:
                m = next(g['m'] for g in grid if g['spec'].family == fam and g['exit'].name == f'{base} {h}')
                cells.append(f"{_pp(m['mean'])} ({_f(m['t'])})")
            md.append(f'| {fam} · {base} | ' + ' | '.join(cells) + ' |')
    md += ['', '## 3 · Selection', '']
    if not survivors:
        md += ['**No configuration passed R1–R5: nothing is selected.**', '']
    else:
        md += [f'{len(survivors)} of {len(grid)} passed R1–R5: ' + ', '.join(g['label'] for g in survivors) + '.', '']
        for g, rows, share in tried:
            md += [f"**{g['label']}** — neighbours positive: {share:.0%} (needs {L1.PLATEAU:.0%})", '',
                   '| neighbour | trades | mean net/trade | t | net ₹ | D1 ₹ | D2 ₹ | max DD | 3m median |',
                   '|---|---|---|---|---|---|---|---|---|']
            md += [f"| {label} | {_n(m['n'])} | {_pp(m['mean'])} | {_f(m['t'])} | {m['net']:+,.0f} | {m['d1']:+,.0f} | "
                   f"{m['d2']:+,.0f} | {_p(m['c_maxdd'])} | {_p(m['r63_med'])} |" for label, m in rows]
            md.append('')
        md += [f"**Selected: {pick['label']}.**" if pick else '**No survivor held up across its neighbours.**', '']

    md += ['## 4 · The short-run question (reported; judged only in the holdout)', '',
           '| book | CAGR | max DD | Sharpe | 1m median | 1m p10 | 3m median | 3m p10 | 3m positive | '
           '6m median | 6m p10 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    rows = [('Momentum B4 on ₹1,50,000 (the bar)', book_eq), ('Momentum B4 on ₹1,00,000', mom_eq)]
    if pick is not None:
        rows += [(f"Swing sleeve: {pick['label']} on ₹50,000", pick['curve']),
                 (f"Swing sleeve at {RISK_HIGH:.1%} risk a trade", extra['hi_curve']),
                 ('Book: momentum ₹1,00,000 + swing ₹50,000', _join(mom_eq, pick['curve'])),
                 (f'Book with the swing sleeve at {RISK_HIGH:.1%} risk', _join(mom_eq, extra['hi_curve']))]
    else:
        best = max(grid, key=lambda g: _z(g['m']['mean']))
        rows += [(f"Best mean net/trade, not selected: {best['label']}", best['curve']),
                 ('Book: momentum ₹1,00,000 + that sleeve', _join(mom_eq, best['curve']))]
    for name, eq in rows:
        m = measure(F, eq, None)
        r21, r126 = L1.rolling(eq, 21), L1.rolling(eq, 126)
        md.append(f"| {name} | {_p(m['c_cagr'])} | {_p(m['c_maxdd'])} | {_f(m['c_sharpe'])} | {_p(m['r21_med'])} | "
                  f"{_p(r21['p10'])} | {_p(m['r63_med'])} | {_p(m['r63_p10'])} | {_w(m['r63_pos'])} | "
                  f"{_p(m['r126_med'])} | {_p(r126['p10'])} |")
    md += ['', '_Rolling returns start at every session; p10 = the 10th percentile (a bad month or quarter)._', '']
    return '\n'.join(md)


def _join(mom, sleeve):
    s = sleeve.reindex(mom.index).ffill().fillna(L1.SLEEVE)
    return mom + s


def _save(out_dir, md, pick):
    with open(os.path.join(out_dir, 'SWING_LAB2.md'), 'w') as fh:
        fh.write(md + '\n')
    if pick is not None:
        try:
            pick['trades'].to_csv(os.path.join(out_dir, 'swing_lab2_pick_trades.csv'), index=False)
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
