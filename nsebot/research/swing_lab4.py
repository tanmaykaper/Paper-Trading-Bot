"""Swing lab, round 4 — concentrated leader rotation under the swing risk rules.

    python -m nsebot.research.swing_lab4 --out research_results

PRE-REGISTERED. Written and committed before this run.

WHY THIS DESIGN. Rounds 1-3 tried 92 configurations on Jul 2017 - Jun 2022
and agree on one point. On NSE, after costs, the only short-horizon drift
is in the market's strongest stocks:
  * leaders (top 10% by 12-1 momentum) beat the market by 0.58% over 10
    sessions, t 8.7
  * every setup without a strength filter lost: gaps, momentum bursts,
    Holy Grail, RSI-2, plain breakouts and 52-week highs
  * holding leaders longer beat every entry pattern and every early exit
    (round 3: selling half on day 3 and trailing on EMA-10/20 cut the
    average winner from 2.3R to about 1R)
The traders whose returns the owner cites scan for the top 1-3% of movers
by 1-, 3- and 6-month gains, put large positions in a few of them, and hold
while they trend. Round 1's reference row ROT3M (top 5 by 3-month return,
weekly) had the highest 3-month median of anything tried: +5.9% with the
market filter, against +7.5% for the ₹1.5L momentum book on that window;
without the filter +7.9%. But it had no stops and fell 47-66%. Round 4 adds
the swing risk rules to it.

THE DESIGN. Every 5 sessions, rank liquid, eligible names by score. Sell a
holding at the next open when it is outside the top 15. While the market
filter F1 is on (equal-weight market above its 50-session average), buy the
best-ranked names inside the top 15 that are not held here and not held by
momentum, into 5 slots, at the next open. Every position has a stop k x
ATR(14) under the signal close (2.5%-10% away; a stop the open gaps through
fills at the open), and is sized to lose 1.5% of sleeve equity at the stop
(the owner's cap), at most 20% of equity, within cash. Same 0.15R cost gate,
Zerodha CNC charges, 5 bps slippage a side, locked bars do not fill.

GRID (9): score {R63 3-month return; R126 6-month return; RQ the mean
percentile of 1-, 3- and 6-month returns, the traders' scan} x stop {2.5 ATR
fixed; 3.5 ATR fixed; 3.5 ATR chandelier, ratcheted under the highest high}.
Shown, not selectable: round 1's ROT3M (no stops, equal weight); the ₹1.5L
momentum book.

SELECTION on discovery only (Jul 2017 - Jun 2022), rounds 1-3's rule. R1
>= 100 trades, >= 30 each half (split 1 Jan 2020); R2 mean net a trade > 0
with t >= 2; R3 net > 0 both halves; R4 > 0 at 15 bps; R5 sleeve drawdown
shallower than 25%. Rank survivors by median rolling 63-session return; the
leader must stay positive in >= 75% of its neighbours (5 slots -> 4 / 6;
band 15 -> 10 / 20; rebalance every 5 -> 3 / 10; k +-0.5 ATR). One design
or none.

CONFIRMATION in the same run, the selected design only, Jul 2022 to the
latest bar, gate H1-H5 = R1-R5 split 1 Jul 2024. Stated now: this window
has been looked at twice (L1, run 48803616550; round 3's VCP, run
48813859936), and both runs showed momentum-type books doing well in
2022-24, so it is not blind for this family. A pass here is weaker evidence
than L1's; the shadow sleeve's forward record decides.

The pre-registered short-run question: does the sleeve's median and 10th
percentile 63-session return beat the ₹1.5L momentum book's on the
confirmation window?
"""

import argparse
import dataclasses
import logging
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..costs import DEFAULT_CHARGES
from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3
from .phase5 import FETCH_START
from .swing_wf import curve_stats

logger = logging.getLogger(__name__)

SLEEVE, MOM_CAPITAL, BOOK = 50_000.0, 100_000.0, 150_000.0
SLIP_BPS, STRESS_BPS = 5.0, 15.0
RISK, MAX_W, COST_R = 0.015, 0.20, 0.15
MIN_STOP, MAX_STOP = 0.025, 0.10
SCORES = ('R63', 'R126', 'RQ')


@dataclass(frozen=True)
class Rot:
    score: str
    k: float = 2.5
    trail: bool = False
    n: int = 5
    band: int = 15
    every: int = 5

    @property
    def label(self):
        return f"{self.score} · {'chandelier' if self.trail else 'stop'} {self.k:g} ATR"


def grid():
    return [Rot(s, k, tr) for s in SCORES for k, tr in ((2.5, False), (3.5, False), (3.5, True))]


def neighbours(r):
    rp = dataclasses.replace
    return [('4 slots', rp(r, n=4)), ('6 slots', rp(r, n=6)), ('band 10', rp(r, band=10)),
            ('band 20', rp(r, band=20)), ('every 3', rp(r, every=3)), ('every 10', rp(r, every=10)),
            (f'{r.k - 0.5:g} ATR', rp(r, k=r.k - 0.5)), (f'{r.k + 0.5:g} ATR', rp(r, k=r.k + 0.5))]


def scores(F):
    """Score arrays, T x N, from closes up to and including t."""
    C = F._closes
    with np.errstate(invalid='ignore', divide='ignore'):
        r126 = (C / C.shift(126) - 1).to_numpy()
        p = [F._pct(F.r21), F._pct(F.r63), F._pct(r126)]
    stack = np.stack(p)
    ok = np.isfinite(stack).all(axis=0)
    rq = np.where(ok, stack.mean(axis=0), np.nan)
    return {'R63': F.r63, 'R126': r126, 'RQ': rq}


# ═════════════════════════════════════════════════════════════════════════════
# Simulator
# ═════════════════════════════════════════════════════════════════════════════
def simulate(F, score, r, start, end, *, capital=SLEEVE, slip_bps=SLIP_BPS, risk=RISK, gate=None, exclude=None):
    """Rank rotation with a stop on every position. Decisions at the close of
    t act at the open of t+1. Returns (equity, trades in L3.COLS)."""
    o, h, l, c, atr = F.o, F.h, F.l, F.c, F.atr
    buy_ok, sell_ok, elig = F.buy_ok, F.sell_ok, F.elig
    slip = slip_bps / 1e4
    T, N = c.shape
    cash = float(capital)
    pos, sell_next, buy_next = {}, {}, []
    last_px = np.full(N, np.nan)
    eq = np.full(T, np.nan)
    rows = []

    def close(j, fill, t, why, bars):
        nonlocal cash
        p = pos.pop(j)
        value = p['q'] * fill
        fee = DEFAULT_CHARGES.cnc(0.0, value)
        cash += value - fee
        buy = p['q'] * p['px']
        net = value - buy - p['fee'] - fee
        rows.append((F.dates[p['t0']], F.dates[t], F.symbols[j], buy, net, p['fee'] + fee, bars, net / buy,
                     net / (p['q'] * p['R']), why, False, (p['best'] - p['px']) / p['R']))

    for t in range(start, end + 1):
        equity_prev = eq[t - 1] if t > start else float(capital)
        for j, why in list(sell_next.items()):
            if j not in pos:
                sell_next.pop(j)
            elif np.isfinite(o[t, j]) and sell_ok[t, j]:
                close(j, o[t, j] * (1 - slip), t, why, t - pos[j]['t0'])
                sell_next.pop(j)
        for j, stp in buy_next:
            if len(pos) >= r.n:
                break
            if j in pos or not np.isfinite(o[t, j]) or not buy_ok[t, j]:
                continue
            px = o[t, j] * (1 + slip)
            per = px - stp
            if per <= 0:
                continue
            q = int(min(risk * equity_prev / per, MAX_W * equity_prev / px, 0.995 * cash / px))
            if q < 1:
                continue
            buy = q * px
            if DEFAULT_CHARGES.cnc(buy, buy) + 2 * slip * buy > COST_R * q * per:
                continue
            fee = DEFAULT_CHARGES.cnc(buy, 0.0, dp_charged=False)
            cash -= buy + fee
            pos[j] = {'q': q, 'px': px, 't0': t, 'stop': stp, 'R': per, 'best': px, 'fee': fee, 'init': stp}
        buy_next = []
        for j in list(pos):
            p = pos[j]
            if j in sell_next:
                continue
            if np.isfinite(l[t, j]) and l[t, j] <= p['stop'] and sell_ok[t, j]:
                fill = min(o[t, j], p['stop']) if np.isfinite(o[t, j]) else p['stop']
                close(j, fill * (1 - slip), t, 'stop' if p['stop'] == p['init'] else 'trailing stop',
                      t - p['t0'] + 1)
        for j, p in pos.items():
            if np.isfinite(h[t, j]):
                p['best'] = max(p['best'], h[t, j])
            if r.trail and np.isfinite(atr[t, j]) and np.isfinite(c[t, j]):
                p['stop'] = max(p['stop'], min(p['best'] - r.k * atr[t, j], c[t, j] * (1 - 1e-6)))
        last_px = np.where(np.isfinite(c[t]), c[t], last_px)
        eq[t] = cash + sum(p['q'] * last_px[j] for j, p in pos.items())
        if (t - start) % r.every or t + 1 > end:
            continue
        sc = np.where(elig[t] & np.isfinite(score[t]), score[t], -np.inf)
        order = np.argsort(-sc, kind='stable')
        rank = np.empty(N, dtype=int)
        rank[order] = np.arange(N)
        valid = np.isfinite(sc)
        for j in pos:
            if j not in sell_next and (not valid[j] or rank[j] >= r.band):
                sell_next[j] = 'rank'
        if gate is not None and not gate[t]:
            continue
        free = r.n - (len(pos) - len(sell_next))
        cand = []
        for j in order[:r.band]:
            if len(cand) >= free or not valid[j]:
                break
            if j in pos or (exclude is not None and exclude[t, j]):
                continue
            cand.append(j)
        dist = np.clip(r.k * atr[t, cand], MIN_STOP * c[t, cand], MAX_STOP * c[t, cand]) if cand else []
        buy_next = [(j, c[t, j] - d) for j, d in zip(cand, dist) if np.isfinite(d)]
    curve = pd.Series(eq[start:end + 1], index=F.dates[start:end + 1])
    return curve, pd.DataFrame(rows, columns=L3.COLS)


def evaluate(F, sc, r, start, end, split, exclude, gate, stress=True, risk=RISK):
    curve, trades = simulate(F, sc[r.score], r, start, end, gate=gate, exclude=exclude, risk=risk)
    st = simulate(F, sc[r.score], r, start, end, gate=gate, exclude=exclude, slip_bps=STRESS_BPS, risk=risk)[1] \
        if stress else None
    return curve, trades, L3.measure(F, curve, trades, st, split)


def rotation_ref(F, start, exclude):
    """Round 1's ROT3M with the market filter: no stops, equal weight."""
    curve, trades = L1.rotation(F, F.r63, start, gate=F.gate, exclude=exclude)
    _, st = L1.rotation(F, F.r63, start, gate=F.gate, exclude=exclude, slip_bps=STRESS_BPS)
    t = trades.assign(partial=False, best_r=np.nan)
    return L3.measure(F, curve, t, st, L1.HALF)


# ═════════════════════════════════════════════════════════════════════════════
# The study
# ═════════════════════════════════════════════════════════════════════════════
def run(out_dir, fetch=None, get_list=None):
    from ..listing import nse_equities
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: nse_equities(os.path.join(out_dir, 'nse_equity_list.json'))))()
    listed = list(dict.fromkeys(listed))
    logger.info(f'fetching {len(listed)} symbols, {FETCH_START} to {end}')
    raw = L1.patient(fetch, listed, FETCH_START, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], FETCH_START, end)[INDEX_SYMBOL]
    coverage = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    if coverage < L3.MIN_COVERAGE:
        md = (f'# Swing lab round 4 — VOID\n\nOnly {coverage:.1%} of {len(listed)} listed symbols returned data '
              f'(needs {L3.MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, None)
        return md

    F = L1.build(raw, index_df)
    assert F.dates[-1] <= L1.DISCOVERY_END, 'holdout data leaked into discovery'
    a, b = F.start, F.end
    logger.info(f'discovery panel {len(F.symbols)} x {len(F.dates)}; {F.dates[a].date()} to {F.dates[b].date()}')
    mom15, _ = L1.momentum_book(F, BOOK, a)
    _, held = L1.momentum_book(F, MOM_CAPITAL, a)
    excl = L3.exclusion(held)
    sc = scores(F)
    rows = []
    for r in grid():
        logger.info(f'  {r.label}')
        curve, trades, m = evaluate(F, sc, r, a, b, L1.HALF, excl, F.gate)
        m['failed'] = L3.rules(m)
        rows.append({'r': r, 'm': m, 'curve': curve})
    ref = rotation_ref(F, a, excl)
    survivors = sorted([x for x in rows if not x['m']['failed']], key=lambda x: -L3._z(x['m']['r63_med']))
    tried, pick = [], None
    for x in survivors[:3]:
        nb = [(name, evaluate(F, sc, rr, a, b, L1.HALF, excl, F.gate, stress=False)[2])
              for name, rr in neighbours(x['r'])]
        share = float(np.mean([L3._ok(m['mean']) and m['mean'] > 0 for _, m in nb]))
        tried.append((x, nb, share))
        if share >= L3.PLATEAU:
            pick = x
            break
    disc = {'n_sym': len(F.symbols), 'd0': F.dates[a], 'd1': F.dates[b], 'rows': rows, 'ref': ref,
            'mom': {k: L1.rolling(mom15, k) for k in (21, 63)}, 'mom_cs': curve_stats(mom15),
            'survivors': survivors, 'tried': tried, 'pick': pick, 'note': note, 'coverage': coverage,
            'n_listed': len(listed)}
    del F, sc, held, excl

    conf = None
    if pick is not None:
        cut = pd.Timestamp(HO.FETCH_FROM)
        raw = {k: d[pd.to_datetime(d['datetime']) >= cut].reset_index(drop=True) for k, d in raw.items()}
        G = HO.build(raw, index_df[pd.to_datetime(index_df['datetime']) >= cut].reset_index(drop=True))
        i, j = HO.window(G)
        mom15, _ = L1.momentum_book(G, BOOK, i)
        mom10, held2 = L1.momentum_book(G, MOM_CAPITAL, i)
        r = pick['r']
        logger.info(f'confirming {r.label} on {G.dates[i].date()} to {G.dates[j].date()}')
        curve, trades, m = evaluate(G, scores(G), r, i, j, L3.MID, L3.exclusion(held2), G.gate)
        m['failed'] = L3.rules(m)
        conf = {'G': G, 'i': i, 'j': j, 'curve': curve, 'trades': trades, 'm': m, 'mom15': mom15, 'mom10': mom10}
    md = report(disc, conf)
    _save(out_dir, md, conf)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def report(d, conf):
    md = ['# Swing lab round 4 — concentrated leader rotation under the swing risk rules', '',
          f"Pre-registered (module docstring, committed before this run). List: {d['note']}; "
          f"{d['coverage']:.1%} of {d['n_listed']} symbols returned data. Discovery panel {d['n_sym']} names, "
          f"{d['d0'].date()} to {d['d1'].date()} (cut at {L1.DISCOVERY_END.date()}). ₹50,000 sleeve, 5 slots, "
          f"1.5% of equity at risk a position, at most 20% in one; Zerodha CNC charges, {SLIP_BPS:.0f} bps a side.",
          '', '## A · The 9 configurations (discovery)', '', L3.HEAD, '|' + '---|' * 19]
    for x in d['rows']:
        md.append(L3._row(x['r'].label, x['m'], ', '.join(x['m']['failed']) or '**passes**'))
    md.append(L3._row("reference: round 1's ROT3M (no stops, equal weight)", d['ref'], 'not selectable'))
    mm, cs = d['mom'], d['mom_cs']
    md += ['', f"Momentum ₹1.5L on the same window: CAGR {L3._p(cs['cagr'])}, max DD {L3._p(cs['maxdd'])}, "
               f"3-month median {L3._p(mm[63]['med'])}, 3-month p10 {L3._p(mm[63]['p10'])}.", '',
           '## B · Selection (discovery only)', '']
    if not d['survivors']:
        md += ['**No configuration passed R1-R5.** Nothing goes to confirmation.', '']
    else:
        md += [f"{len(d['survivors'])} of {len(d['rows'])} passed R1-R5: "
               + ', '.join(x['r'].label for x in d['survivors']) + '.', '']
        for x, nb, share in d['tried']:
            md += [f"**{x['r'].label}**: neighbours positive {share:.0%} (needs {L3.PLATEAU:.0%})", '',
                   '| neighbour | trades | net / trade | t | net ₹ | half 1 ₹ | half 2 ₹ | max DD | 3m median |',
                   '|---|---|---|---|---|---|---|---|---|']
            md += [f"| {name} | {L3._n(m['n'])} | {L3._pp(m['mean'])} | {L3._f(m['t'])} | {m['net']:+,.0f} | "
                   f"{m['d1']:+,.0f} | {m['d2']:+,.0f} | {L3._p(m['c_maxdd'])} | {L3._p(m['r63_med'])} |"
                   for name, m in nb]
            md.append('')
        md += [f"**Selected: {d['pick']['r'].label}.**" if d['pick'] else
               '**No survivor held across its neighbours.**', '']
    if conf is not None:
        md += L3.confirmation(d['pick']['r'].label, conf, '## C')
    return '\n'.join(md)


def _save(out_dir, md, conf):
    with open(os.path.join(out_dir, 'SWING_LAB4.md'), 'w') as fh:
        fh.write(md + '\n')
    if conf is not None:
        try:
            conf['trades'].to_csv(os.path.join(out_dir, 'swing_lab4_confirm_trades.csv'), index=False)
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
