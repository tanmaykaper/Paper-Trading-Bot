"""Swing lab, round 3 — the methods swing traders publish, built exactly and costed.

    python -m nsebot.research.swing_lab3 --out research_results

PRE-REGISTERED. Written and committed before this run. Rounds 1-2 tested
our own trigger ideas with our own exits (a 2.5 x ATR stop, a trail or a
time limit). The owner's challenge: test what working swing traders
actually do. Their published methods share one structure, and it is not
ours:
  * trade the market's strongest stocks, only while the market is rising
  * enter where the stop can be tight (the breakout day's low, a base low)
  * sell part of the position into strength after 3-5 days, move the stop
    on the rest to breakeven, and trail it on the 10- or 20-day average,
    with no time limit: a few big winners pay for many small losers

THE SETUPS (each as its author describes it, translated to daily bars;
entry at the next session's open, never on the signal bar):
  QBO  breakout after a big move (Kullamagi): top 5% of liquid stocks by
       3- or 6-month return, average daily range >= 3%, the prior 10
       sessions within 3 x ATR (a tight base) with the 10-day average over
       the 20-day and the prior close above the 20-day; today closes above
       the base's high on >= 1.5x volume. Stop: today's low (skipped when
       that is more than one average daily range below the close)
  EP   episodic pivot (Kullamagi, Bonde): opens >= 8% above the prior close
       on >= 3x volume, closes at or above its open, in the top half of its
       range. Stop: the gap day's low (at most 10% away)
  VCP  trend template + volatility contraction (Minervini): close above the
       50-, 150- and 200-day averages in that order, the 200-day rising for
       a month, >= 30% above the 52-week low and within 25% of the high,
       12-month return in the top 30%; the prior 10 sessions' range at most
       half the prior 40 sessions', on lower volume; today closes above the
       prior 10-day high on >= 1.5x volume. Stop: the base's low, at most
       8% away (his maximum loss), at least 2%
  HG   "Holy Grail" (Raschke): ADX(14) >= 30 and rising, EMA-20 rising, a
       low at or under EMA-20 in the last 3 sessions, today closes above
       yesterday's high. Stop: the 3-session low, 2.5%-10% away
  RSI2 (Connors): above the 200-day average, RSI(2) under 5. Exit on the
       first close above the 5-day average, or 10 sessions; disaster stop
       2.5 x ATR (2.5%-10%)
  MB   momentum burst (Bonde): up >= 4% on volume above yesterday's, closing
       in the top 30% of the range, after a prior 3 sessions up < 4%. Stop:
       today's low (1%-10%)
  LPB  round 2's leader pullback (L1's entry), for the new exits

THE EXITS:
  XP10 / XP20  the traders' management: initial stop as above; at the 3rd
       session's close, if the trade is up, sell half at the next open and
       move the stop on the rest to entry + 0.3% (costs); from the 3rd
       session on, the first close under EMA-10 (XP10) or EMA-20 (XP20)
       sells everything left at the next open. Safety limit 120 sessions
  HOLD30  L1's: the stop, or 30 sessions
  XR      RSI2's own exit;  X5  MB's own: 5 sessions
  Every sale is a separate CNC sale (its own DP charge).

FILTERS: F1 equal-weight eligible market above its 50-session average
(rounds 1-2); F2 the same market above both its 10- and 20-session EMAs
(the traders' rule). RSI2 also without one (F0), as Connors runs it.

GRID (32 configurations): QBO, EP, VCP, HG x {XP10, XP20, HOLD30} x
{F1, F2}; RSI2 x XR x {F0, F1}; MB x {X5, XP10} x {F1, F2}; LPB x {XP10,
XP20} x F1. Book exactly rounds 1-2's: ₹50,000 sleeve, 1.0% of equity at
risk a trade, at most 30% in one name, 5 slots, the 0.15R cost gate,
Zerodha CNC charges, 5 bps slippage a side, momentum's names excluded,
locked (circuit) bars do not fill.

SELECTION on discovery only (Jul 2017 - Jun 2022; every array cut there):
rounds 1-2's rule. R1 >= 100 trades, >= 30 each half (split 1 Jan 2020);
R2 mean net return a trade > 0 with t >= 2; R3 net > 0 in both halves; R4
mean > 0 at 15 bps; R5 sleeve drawdown shallower than 25%. Survivors are
ranked by median rolling 63-session sleeve return; the leader must stay
positive in >= 75% of its one-step neighbours (its setup's main thresholds
one notch each way; partial at day 2 / 5; for HOLD30 25 / 35 sessions).
One design or none.

CONFIRMATION, same run, after selection and only for the selected design:
Jul 2022 to the latest bar, the same simulator, gate H1-H5 = R1-R5 with
halves split 1 Jul 2024. A caveat stated now: that window was used once
before (L1, run 48803616550), so its market path is known; no design
here was ever measured on it. 92 configurations will have been tried on
discovery across three rounds: only the confirmation, and then the shadow
sleeve's forward record, can say an edge is real.

REPORTED, NOT USED TO CHOOSE: an event study of each setup (excess return
over the market 5/10/20/40 sessions after entry, discovery only); exit
reasons and the payoff shape (win rate, average win and loss in R) of
every configuration; the selected design against momentum in the short
run (63-session median and 10th percentile, defined as in the holdout).
"""

import argparse
import dataclasses
import logging
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..costs import DEFAULT_CHARGES
from . import swing_holdout as HO
from . import swing_lab as L1
from .phase5 import FETCH_START
from .swing_wf import curve_stats

logger = logging.getLogger(__name__)

HOLDOUT_FROM, MID = pd.Timestamp('2022-07-01'), pd.Timestamp('2024-07-01')
MIN_COVERAGE = 0.90
SLEEVE, MOM_CAPITAL, BOOK = 50_000.0, 100_000.0, 150_000.0
SLIP_BPS, STRESS_BPS = 5.0, 15.0
RISK, SLOTS, CAP_PCT, COST_R = 0.010, 5, 0.30, 0.15
BE_COST = 0.003
SAFETY_HOLD = 120
HORIZONS = (5, 10, 20, 40)
MIN_TRADES, MIN_HALF, MIN_T, MAX_DD, PLATEAU, MIN_JUDGE = 100, 30, 2.0, 0.25, 0.75, 30


@dataclass(frozen=True)
class Setup:
    family: str
    lead: float = 0.05            # QBO: top share by 3/6-month return; LPB: by 12-1 momentum
    adr: float = 0.03             # QBO: minimum average daily range
    base: float = 3.0             # QBO: prior 10-session range <= base x ATR
    rvol: float = 1.5             # QBO / VCP breakout volume
    gap: float = 0.08             # EP
    ep_vol: float = 3.0           # EP
    contraction: float = 0.5      # VCP: 10-session range / 40-session range
    rs: float = 0.70              # VCP: 12-month return percentile
    adx: float = 30.0             # HG
    rsi: float = 5.0              # RSI2
    burst: float = 0.04           # MB


@dataclass(frozen=True)
class Exit3:
    name: str
    kind: str                     # 'XP' | 'HOLD' | 'XR' | 'TIME'
    ema: int = 10                 # XP trail average
    partial_day: int = 3
    max_hold: int = SAFETY_HOLD


XP10 = Exit3('XP10', 'XP', ema=10)
XP20 = Exit3('XP20', 'XP', ema=20)
HOLD30 = Exit3('HOLD30', 'HOLD', max_hold=30)
XR = Exit3('XR', 'XR', max_hold=10)
X5 = Exit3('X5', 'TIME', max_hold=5)


def grid():
    out = []
    for fam in ('QBO', 'EP', 'VCP', 'HG'):
        for ex in (XP10, XP20, HOLD30):
            for f in ('F1', 'F2'):
                out.append((Setup(fam), ex, f))
    out += [(Setup('RSI2'), XR, f) for f in ('F0', 'F1')]
    out += [(Setup('MB'), ex, f) for ex in (X5, XP10) for f in ('F1', 'F2')]
    out += [(Setup('LPB', lead=0.10), ex, 'F1') for ex in (XP10, XP20)]
    return out


def label(s, ex, f):
    return f'{s.family} · {ex.name} · {f}'


# ═════════════════════════════════════════════════════════════════════════════
# Features on top of the round 1-2 lab (every one causal: row t uses bars <= t)
# ═════════════════════════════════════════════════════════════════════════════
class Lab3:

    def __init__(self, F):
        self.F = F
        C = F._closes
        H, Lo = pd.DataFrame(F.h), pd.DataFrame(F.l)
        V = pd.DataFrame(F.P.a['volume'])
        prev = C.shift(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            self.e10 = C.ewm(span=10, adjust=False).mean().to_numpy()
            self.sma = {n: C.rolling(n, min_periods=n).mean().to_numpy() for n in (5, 10, 20, 50, 150, 200)}
            self.sma200_21 = C.rolling(200, min_periods=200).mean().shift(21).to_numpy()
            self.lo252 = C.rolling(252, min_periods=200).min().to_numpy()
            self.hi252 = C.rolling(252, min_periods=200).max().to_numpy()
            self.pct63 = F._pct(F.r63)
            self.pct126 = F._pct((C / C.shift(126) - 1).to_numpy())
            self.pct252 = F._pct((C / C.shift(252) - 1).to_numpy())
            self.adr = (H / Lo - 1).rolling(20, min_periods=10).mean().to_numpy()
            self.range40 = (H.shift(1).rolling(40, min_periods=40).max()
                            - Lo.shift(1).rolling(40, min_periods=40).min()).to_numpy()
            self.ll10 = Lo.shift(1).rolling(10, min_periods=10).min().to_numpy()
            self.ll3 = Lo.rolling(3, min_periods=3).min().to_numpy()
            self.vol10 = V.shift(1).rolling(10, min_periods=10).mean().to_numpy()
            self.vol50 = V.shift(1).rolling(50, min_periods=50).mean().to_numpy()
            self.v, self.v_prev = V.to_numpy(), V.shift(1).to_numpy()
            self.clv = ((C - Lo) / (H - Lo)).to_numpy()
            self.ret1 = (C / prev - 1).to_numpy()
            self.r3_prev = (prev / C.shift(4) - 1).to_numpy()
            self.c_prev = prev.to_numpy()
            self.e20_5 = pd.DataFrame(F.e20).shift(5).to_numpy()
            self.adx = _adx(H, Lo, C).to_numpy()
            self.adx_2 = pd.DataFrame(self.adx).shift(2).to_numpy()
            self.rsi2 = _rsi(C, 2).to_numpy()
        self.ema = {10: self.e10, 20: F.e20}
        m = F.market
        self.f2 = ((m > m.ewm(span=10, adjust=False).mean()) & (m > m.ewm(span=20, adjust=False).mean())).to_numpy()

    def gate(self, f):
        return {'F0': None, 'F1': self.F.gate, 'F2': self.f2}[f]


def _adx(H, L, C, n=14):
    up, dn = H - H.shift(1), L.shift(1) - L
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    prev = C.shift(1)
    tr = np.fmax(H - L, np.fmax((H - prev).abs(), (L - prev).abs()))
    a = 1.0 / n
    atr = tr.ewm(alpha=a, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=a, adjust=False).mean() / atr
    ndi = 100 * ndm.ewm(alpha=a, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    return dx.ewm(alpha=a, adjust=False).mean()


def _rsi(C, n):
    d = C.diff()
    au = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    ad = (-d).clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = au / ad
    return (100 - 100 / (1 + rs)).where(ad > 0, 100.0)


def signals(X, s):
    """(signal, stop, order), all T x N, decided at the close."""
    F = X.F
    c, l, o = F.c, F.l, F.o
    sma = X.sma
    with np.errstate(invalid='ignore', divide='ignore'):
        if s.family == 'QBO':
            lead = np.fmax(np.nan_to_num(X.pct63), np.nan_to_num(X.pct126)) >= 1 - s.lead
            prev = (lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]]))
            sig = (F.elig & lead & (X.adr >= s.adr) & (F.base10 <= s.base * F.atr_prev)
                   & (prev(sma[10]) > prev(sma[20])) & (X.c_prev > prev(sma[20]))
                   & (c > F.hh10) & (F.rvol >= s.rvol) & ((c - l) <= X.adr * c))
            stop = np.minimum(l, c * 0.99)
            order = np.fmax(np.nan_to_num(X.pct63), np.nan_to_num(X.pct126))
        elif s.family == 'EP':
            gap = o / X.c_prev - 1
            sig = F.elig & (gap >= s.gap) & (F.rvol >= s.ep_vol) & (c >= o) & (X.clv >= 0.5)
            stop = np.clip(l, c * 0.90, c * 0.99)
            order = F.rvol
        elif s.family == 'VCP':
            tmpl = ((c > sma[50]) & (sma[50] > sma[150]) & (sma[150] > sma[200]) & (c > sma[150]) & (c > sma[200])
                    & (sma[200] > X.sma200_21) & (c >= 1.30 * X.lo252) & (c >= 0.75 * X.hi252)
                    & (np.nan_to_num(X.pct252) >= s.rs))
            contr = (F.base10 <= s.contraction * X.range40) & (X.vol10 < X.vol50)
            sig = F.elig & tmpl & contr & (c > F.hh10) & (F.rvol >= s.rvol)
            stop = np.clip(X.ll10, c * 0.92, c * 0.98)
            order = X.pct252
        elif s.family == 'HG':
            sig = (F.elig & (X.adx >= s.adx) & (X.adx > X.adx_2) & (F.e20 > X.e20_5) & (X.ll3 <= F.e20)
                   & (c > F.h_prev) & (c > F.e20))
            stop = np.clip(X.ll3, c * 0.90, c * 0.975)
            order = X.adx
        elif s.family == 'RSI2':
            sig = F.elig & (c > sma[200]) & (X.rsi2 < s.rsi)
            stop = c - np.clip(2.5 * F.atr, 0.025 * c, 0.10 * c)
            order = -X.rsi2
        elif s.family == 'MB':
            sig = (F.elig & (X.ret1 >= s.burst) & (X.v > X.v_prev) & (X.clv >= 0.7) & (X.r3_prev < s.burst))
            stop = np.clip(l, c * 0.90, c * 0.99)
            order = F.rvol
        elif s.family == 'LPB':
            sig = F.elig & F.lead(s.lead) & (l <= F.e20) & (c > F.e20) & (c > F.e50)
            stop = c - np.clip(2.5 * F.atr, 0.025 * c, 0.10 * c)
            order = F.mom
        else:
            raise ValueError(s.family)
    sig = np.asarray(sig, dtype=bool) & np.isfinite(stop) & (stop < c)
    return sig, stop, np.nan_to_num(order, nan=-np.inf)


# ═════════════════════════════════════════════════════════════════════════════
# Simulator: rounds 1-2's, plus a partial sale and an average trail
# ═════════════════════════════════════════════════════════════════════════════
COLS = L1.TRADE_COLS + ['partial', 'best_r']


def simulate(X, sig, stop, order, ex, start, end, *, capital=SLEEVE, slip_bps=SLIP_BPS, risk=RISK, slots=SLOTS,
             gate=None, exclude=None, cap=CAP_PCT):
    """One sleeve, session by session. Decisions at the close of t act at
    the open of t+1; a stop fills at the stop, or the open if the bar gapped
    through it; locked bars do not fill. One row per round trip (a partial
    sale is part of its trade). Returns (equity, trades)."""
    F = X.F
    o, h, l, c = F.o, F.h, F.l, F.c
    ema = X.ema.get(ex.ema)
    sma5 = X.sma[5]
    buy_ok, sell_ok = F.buy_ok, F.sell_ok
    slip = slip_bps / 1e4
    T, N = c.shape
    cash = float(capital)
    pos, pending_in, out_full, out_half = {}, [], {}, set()
    last_px = np.full(N, np.nan)
    eq = np.full(T, np.nan)
    rows = []

    def sell(j, qty, fill, t, why, bars):
        nonlocal cash
        p = pos[j]
        value = qty * fill
        fee = DEFAULT_CHARGES.cnc(0.0, value)
        cash += value - fee
        p['q'] -= qty
        p['sold'] += value
        p['fees'] += fee
        if p['q'] <= 0:
            pos.pop(j)
            buy = p['q0'] * p['px']
            net = p['sold'] - buy - p['fees']
            rows.append((F.dates[p['t0']], F.dates[t], F.symbols[j], buy, net, p['fees'], bars,
                         net / buy, net / (p['q0'] * p['R']), why, p['partial'], (p['best'] - p['px']) / p['R']))

    for t in range(start, end + 1):
        equity_prev = eq[t - 1] if t > start else float(capital)
        for j in list(out_half):
            out_half.discard(j)
            if j in pos and j not in out_full and np.isfinite(o[t, j]) and sell_ok[t, j]:
                half = pos[j]['q'] // 2
                if 0 < half < pos[j]['q']:
                    sell(j, half, o[t, j] * (1 - slip), t, 'partial', t - pos[j]['t0'])
                    pos[j]['partial'] = True
        for j, why in list(out_full.items()):
            if j not in pos:
                out_full.pop(j)
                continue
            if np.isfinite(o[t, j]) and sell_ok[t, j]:
                sell(j, pos[j]['q'], o[t, j] * (1 - slip), t, why, t - pos[j]['t0'])
                out_full.pop(j)
        for j, stp in pending_in:
            if len(pos) >= slots:
                break
            if j in pos or not np.isfinite(o[t, j]) or not buy_ok[t, j]:
                continue
            px = o[t, j] * (1 + slip)
            per = px - stp
            if per <= 0:
                continue
            q = int(min(risk * equity_prev / per, cap * equity_prev / px, 0.995 * cash / px))
            if q < 1:
                continue
            buy = q * px
            if DEFAULT_CHARGES.cnc(buy, buy) + 2 * slip * buy > COST_R * q * per:
                continue
            fee = DEFAULT_CHARGES.cnc(buy, 0.0, dp_charged=False)
            cash -= buy + fee
            pos[j] = {'q': q, 'q0': q, 'px': px, 't0': t, 'stop': stp, 'R': per, 'best': px, 'fees': fee, 'sold': 0.0,
                      'partial': False, 'armed': False}
        pending_in = []
        for j in list(pos):
            p = pos[j]
            if j in out_full:
                continue
            if np.isfinite(l[t, j]) and l[t, j] <= p['stop'] and sell_ok[t, j]:
                fill = min(o[t, j], p['stop']) if np.isfinite(o[t, j]) else p['stop']
                sell(j, p['q'], fill * (1 - slip), t, 'breakeven stop' if p['armed'] else 'stop', t - p['t0'] + 1)
        for j, p in pos.items():
            if j in out_full or not np.isfinite(c[t, j]):
                continue
            held = t - p['t0'] + 1
            if np.isfinite(h[t, j]):
                p['best'] = max(p['best'], h[t, j])
            why = None
            if ex.kind == 'XP':
                if held == ex.partial_day and c[t, j] > p['px'] and not p['armed']:
                    out_half.add(j)
                    p['armed'] = True
                    p['stop'] = max(p['stop'], p['px'] * (1 + BE_COST))
                if held >= ex.partial_day and np.isfinite(ema[t, j]) and c[t, j] < ema[t, j]:
                    why = f'close < EMA-{ex.ema}'
            elif ex.kind == 'XR' and np.isfinite(sma5[t, j]) and c[t, j] > sma5[t, j]:
                why = 'close > SMA-5'
            if why is None and held >= ex.max_hold:
                why = 'time'
            if why:
                out_full[j] = why
                out_half.discard(j)
        last_px = np.where(np.isfinite(c[t]), c[t], last_px)
        eq[t] = cash + sum(p['q'] * last_px[j] for j, p in pos.items())
        if t + 1 > end or (gate is not None and not gate[t]):
            continue
        free = slots - len(pos) + len(out_full)
        if free <= 0:
            continue
        cand = np.flatnonzero(sig[t] & (exclude[t] == 0 if exclude is not None else True))
        cand = [j for j in cand[np.argsort(-order[t, cand], kind='stable')] if j not in pos][:free]
        pending_in = [(j, stop[t, j]) for j in cand]
    curve = pd.Series(eq[start:end + 1], index=F.dates[start:end + 1])
    return curve, pd.DataFrame(rows, columns=COLS)


# ═════════════════════════════════════════════════════════════════════════════
# Measures
# ═════════════════════════════════════════════════════════════════════════════
def payoff(t):
    if t is None or len(t) == 0:
        return {'avg_win_r': np.nan, 'avg_loss_r': np.nan, 'big': np.nan}
    r = t['net_r'].astype(float)
    w, lo = r[r > 0], r[r <= 0]
    return {'avg_win_r': float(w.mean()) if len(w) else np.nan, 'avg_loss_r': float(lo.mean()) if len(lo) else np.nan,
            'big': float((r >= 3).mean())}


def measure(F, curve, trades, stress, split):
    s = L1.trade_stats(trades)
    x = pd.to_datetime(trades['exit_time']) if len(trades) else pd.Series(dtype='datetime64[ns]')
    a, b = (trades[x < split], trades[x >= split]) if len(trades) else (trades, trades)
    out = dict(s, **payoff(trades), d1=float(a['net_pnl'].sum()) if len(a) else 0.0,
               d2=float(b['net_pnl'].sum()) if len(b) else 0.0, n1=len(a), n2=len(b),
               stress=L1.trade_stats(stress)['mean'] if stress is not None else np.nan,
               **{f'c_{k}': v for k, v in curve_stats(curve).items()})
    for k in (21, 63, 126):
        for kk, v in L1.rolling(curve, k).items():
            out[f'r{k}_{kk}'] = v
    return out


def rules(m):
    failed = []
    if not (m['n'] >= MIN_TRADES and m['n1'] >= MIN_HALF and m['n2'] >= MIN_HALF):
        failed.append('R1')
    if not (_ok(m['mean']) and m['mean'] > 0 and _ok(m['t']) and m['t'] >= MIN_T):
        failed.append('R2')
    if not (m['d1'] > 0 and m['d2'] > 0):
        failed.append('R3')
    if not (_ok(m['stress']) and m['stress'] > 0):
        failed.append('R4')
    if not (_ok(m['c_maxdd']) and m['c_maxdd'] > -MAX_DD):
        failed.append('R5')
    return failed


def neighbours(s, ex):
    r = dataclasses.replace
    by = {'QBO': [('top 3%', r(s, lead=0.03)), ('top 10%', r(s, lead=0.10)), ('ADR 2.5%', r(s, adr=0.025)),
                  ('ADR 3.5%', r(s, adr=0.035)), ('base 2.5 ATR', r(s, base=2.5)), ('base 3.5 ATR', r(s, base=3.5)),
                  ('volume 1.2x', r(s, rvol=1.2)), ('volume 2x', r(s, rvol=2.0))],
          'EP': [('gap 6%', r(s, gap=0.06)), ('gap 10%', r(s, gap=0.10)), ('volume 2x', r(s, ep_vol=2.0)),
                 ('volume 4x', r(s, ep_vol=4.0))],
          'VCP': [('contraction 0.4', r(s, contraction=0.4)), ('contraction 0.6', r(s, contraction=0.6)),
                  ('RS top 40%', r(s, rs=0.60)), ('RS top 20%', r(s, rs=0.80)), ('volume 1.2x', r(s, rvol=1.2)),
                  ('volume 2x', r(s, rvol=2.0))],
          'HG': [('ADX 25', r(s, adx=25.0)), ('ADX 35', r(s, adx=35.0))],
          'RSI2': [('RSI < 2.5', r(s, rsi=2.5)), ('RSI < 10', r(s, rsi=10.0))],
          'MB': [('burst 3%', r(s, burst=0.03)), ('burst 5%', r(s, burst=0.05))],
          'LPB': [('top 5%', r(s, lead=0.05)), ('top 20%', r(s, lead=0.20))]}
    out = [(name, sp, ex) for name, sp in by[s.family]]
    if ex.kind == 'XP':
        out += [(f'partial at day {d}', s, dataclasses.replace(ex, partial_day=d)) for d in (2, 5)]
    elif ex.kind in ('HOLD', 'TIME'):
        d = 5 if ex.kind == 'HOLD' else 2
        out += [(f'{ex.max_hold + k} sessions', s, dataclasses.replace(ex, max_hold=ex.max_hold + k)) for k in (-d, d)]
    return out


def forward(F):
    T = F.c.shape[0]
    out = {}
    for k in HORIZONS:
        fwd = np.full(F.c.shape, np.nan)
        with np.errstate(invalid='ignore', divide='ignore'):
            fwd[:T - k] = F.c[k:] / F.o[1:T - k + 1] - 1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mkt = np.nanmean(np.where(F.elig & np.isfinite(fwd), np.clip(fwd, -0.5, 0.5), np.nan), axis=1)
        out[k] = (fwd, mkt)
    return out


def event_row(fw, mask, a, b):
    res = {}
    for k in HORIZONS:
        fwd, mkt = fw[k]
        m = mask.copy()
        m[:a] = False
        m[b:] = False
        m &= np.isfinite(fwd)
        tt, jj = np.nonzero(m)
        if len(tt) == 0:
            res[k] = (np.nan, np.nan, 0)
            continue
        ex = np.clip(fwd[tt, jj] - mkt[tt], -0.5, 0.5)
        by = pd.Series(ex).groupby(tt).mean()
        sd = by.std()
        res[k] = (float(by.mean()), float(by.mean() / (sd / np.sqrt(len(by)))) if len(by) > 1 and sd > 0 else np.nan,
                  int(len(tt)))
    return res


def exclusion(held):
    ex = np.zeros(held.shape, dtype=np.int8)
    ex[:] = held > 0
    ex[:-1] |= (held[1:] > 0)
    return ex


def evaluate(X, s, ex, f, exclude, start, end, split, stress=True, risk=RISK):
    sig, stop, order = signals(X, s)
    g = X.gate(f)
    curve, trades = simulate(X, sig, stop, order, ex, start, end, gate=g, exclude=exclude, risk=risk)
    st = simulate(X, sig, stop, order, ex, start, end, gate=g, exclude=exclude, slip_bps=STRESS_BPS, risk=risk)[1] \
        if stress else None
    return curve, trades, measure(X.F, curve, trades, st, split)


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
    if coverage < MIN_COVERAGE:
        md = (f'# Swing lab round 3 — VOID\n\nOnly {coverage:.1%} of {len(listed)} listed symbols returned data '
              f'(needs {MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, None)
        return md

    # ── discovery ──────────────────────────────────────────────────────────
    F = L1.build(raw, index_df)
    assert F.dates[-1] <= L1.DISCOVERY_END, 'holdout data leaked into discovery'
    X = Lab3(F)
    a, b = F.start, F.end
    logger.info(f'discovery panel {len(F.symbols)} x {len(F.dates)}; {F.dates[a].date()} to {F.dates[b].date()}')
    _, held = L1.momentum_book(F, MOM_CAPITAL, a)
    excl = exclusion(held)
    fw = forward(F)
    events = {}
    for fam in ('QBO', 'EP', 'VCP', 'HG', 'RSI2', 'MB', 'LPB'):
        sig, _, _ = signals(X, Setup(fam, lead=0.10) if fam == 'LPB' else Setup(fam))
        events[fam] = event_row(fw, sig, a, b + 1)
    rows = []
    for s, ex, f in grid():
        logger.info(f'  {label(s, ex, f)}')
        curve, trades, m = evaluate(X, s, ex, f, excl, a, b, L1.HALF)
        m['failed'] = rules(m)
        rows.append({'label': label(s, ex, f), 'setup': s, 'exit': ex, 'filt': f, 'm': m, 'trades': trades})
    ref = evaluate(X, Setup('LPB', lead=0.10), HOLD30, 'F1', excl, a, b, L1.HALF)[2]
    survivors = sorted([r for r in rows if not r['m']['failed']], key=lambda r: -_z(r['m']['r63_med']))
    tried, pick = [], None
    for r in survivors[:3]:
        nb = []
        for name, s, ex in neighbours(r['setup'], r['exit']):
            nb.append((name, evaluate(X, s, ex, r['filt'], excl, a, b, L1.HALF, stress=False)[2]))
        share = float(np.mean([_ok(m['mean']) and m['mean'] > 0 for _, m in nb])) if nb else 0.0
        tried.append((r, nb, share))
        if share >= PLATEAU:
            pick = r
            break
    disc = {'n_sym': len(F.symbols), 'd0': F.dates[a], 'd1': F.dates[b], 'events': events, 'rows': rows, 'ref': ref, 'survivors': survivors, 'tried': tried,
            'pick': pick, 'note': note, 'coverage': coverage, 'n_listed': len(listed)}
    del X, F, fw, held, excl

    # ── confirmation: the selected design only ─────────────────────────────
    conf = None
    if pick is not None:
        cut = pd.Timestamp(HO.FETCH_FROM)          # the holdout's own panel: bars from its fetch date
        raw = {k: d[pd.to_datetime(d['datetime']) >= cut].reset_index(drop=True) for k, d in raw.items()}
        G = HO.build(raw, index_df[pd.to_datetime(index_df['datetime']) >= cut].reset_index(drop=True))
        Y = Lab3(G)
        i, j = HO.window(G)
        mom15, _ = L1.momentum_book(G, BOOK, i)
        mom10, held2 = L1.momentum_book(G, MOM_CAPITAL, i)
        ex2 = exclusion(held2)
        logger.info(f"confirming {pick['label']} on {G.dates[i].date()} to {G.dates[j].date()}")
        curve, trades, m = evaluate(Y, pick['setup'], pick['exit'], pick['filt'], ex2, i, j, MID)
        m['failed'] = rules(m)
        conf = {'G': G, 'i': i, 'j': j, 'curve': curve, 'trades': trades, 'm': m, 'mom15': mom15, 'mom10': mom10}
    md = report(disc, conf)
    _save(out_dir, md, conf)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
HEAD = ('| configuration | trades | win | PF | net / trade | t | avg win R | avg loss R | ≥3R | avg hold | net ₹ | '
        'half 1 ₹ | half 2 ₹ | 15 bps | CAGR | max DD | 3m median | 3m p10 | rules failed |')


def _row(name, m, tail):
    return (f"| {name} | {_n(m['n'])} | {_w(m['win'])} | {_f(m['pf'])} | {_pp(m['mean'])} | {_f(m['t'])} | "
            f"{_f(m['avg_win_r'])} | {_f(m['avg_loss_r'])} | {_w(m['big'])} | {_f(m['hold'])} | {m['net']:+,.0f} | "
            f"{m['d1']:+,.0f} | {m['d2']:+,.0f} | {_pp(m['stress'])} | {_p(m['c_cagr'])} | {_p(m['c_maxdd'])} | "
            f"{_p(m['r63_med'])} | {_p(m['r63_p10'])} | {tail} |")


def report(d, conf):
    md = ['# Swing lab round 3 — the traders\' methods, built exactly and costed', '',
          f"Pre-registered (module docstring, committed before this run). List: {d['note']}; "
          f"{d['coverage']:.1%} of {d['n_listed']} symbols returned data. Discovery panel {d['n_sym']} names, "
          f"{d['d0'].date()} to {d['d1'].date()} (cut at {L1.DISCOVERY_END.date()}). Zerodha CNC "
          f"charges on every fill, every sale its own DP charge, {SLIP_BPS:.0f} bps slippage a side.", '',
          '## A · What each setup does next (discovery, excess over the equal-weight market, per-date mean)', '',
          '| setup | events | 5d | 10d | 20d | 40d | t 20d |', '|---|---|---|---|---|---|---|']
    for fam, e in d['events'].items():
        md.append(f"| {fam} | {e[20][2]:,} | " + ' | '.join(_pp(e[k][0]) for k in HORIZONS) + f" | {_f(e[20][1])} |")

    md += ['', '## B · The 32 configurations (discovery, ₹50,000 sleeve, 1% risk a trade)', '', HEAD, '|' + '---|' * 19]
    for r in d['rows']:
        md.append(_row(r['label'], r['m'], ', '.join(r['m']['failed']) or '**passes**'))
    md.append(_row('reference: L1 (LPB · HOLD30 · F1)', d['ref'], 'chosen in round 2'))
    md += ['', '_avg win R / avg loss R: mean net R of winning / losing trades; ≥3R: share of trades netting 3R '
               f'or more; ⚠ = under {MIN_JUDGE} trades._', '']

    md += ['## C · Selection (discovery only)', '']
    if not d['survivors']:
        md += ['**No configuration passed R1-R5.** Nothing goes to confirmation.', '']
    else:
        md += [f"{len(d['survivors'])} of {len(d['rows'])} passed R1-R5: "
               + ', '.join(r['label'] for r in d['survivors']) + '.', '']
        for r, nb, share in d['tried']:
            md += [f"**{r['label']}**: neighbours positive {share:.0%} (needs {PLATEAU:.0%})", '',
                   '| neighbour | trades | net / trade | t | net ₹ | half 1 ₹ | half 2 ₹ | max DD |',
                   '|---|---|---|---|---|---|---|---|']
            md += [f"| {name} | {_n(m['n'])} | {_pp(m['mean'])} | {_f(m['t'])} | {m['net']:+,.0f} | {m['d1']:+,.0f} | "
                   f"{m['d2']:+,.0f} | {_p(m['c_maxdd'])} |" for name, m in nb]
            md.append('')
        md += [f"**Selected: {d['pick']['label']}.**" if d['pick'] else '**No survivor held across its neighbours.**', '']

    if conf is not None:
        md += confirmation(d['pick']['label'], conf, '## D')
    return '\n'.join(md)


def confirmation(label, conf, head):
    """The confirmation section: the gate, exits, curves against momentum, years."""
    G, m = conf['G'], conf['m']
    ok = not m['failed']
    md = [f"{head} · Confirmation: {label}, {G.dates[conf['i']].date()} to {G.dates[conf['j']].date()}",
          '', f"**{'PASS' if ok else 'FAIL'}** (H1-H5 = R1-R5, halves split {MID.date()})"
          + ('' if ok else f": failed {', '.join(m['failed'])}") + '.', '', HEAD, '|' + '---|' * 19,
          _row(label, m, ', '.join(m['failed']) or 'passes'), '']
    t = conf['trades']
    if len(t):
        md += ['| exit | trades | win | net ₹ | net / trade |', '|---|---|---|---|---|']
        for why, x in sorted(t.groupby('exit_reason'), key=lambda kv: -len(kv[1])):
            md.append(f"| {why} | {len(x)} | {_w((x['net_pnl'] > 0).mean())} | {x['net_pnl'].sum():+,.0f} | "
                      f"{_pp(x['net_ret'].mean())} |")
    curves = {'selected sleeve': conf['curve'], 'momentum ₹1.5L': conf['mom15'],
              'book: mom ₹1L + sleeve': HO._join(conf['mom10'], conf['curve'])}
    md += ['', '| curve | CAGR | max DD | Sharpe | 21d median | 63d median | 63d p10 | 63d % up | 126d median |',
           '|---|---|---|---|---|---|---|---|---|']
    rr = {}
    for k, eq in curves.items():
        cs, x21, x63, x126 = curve_stats(eq), L1.rolling(eq, 21), L1.rolling(eq, 63), L1.rolling(eq, 126)
        rr[k] = x63
        md.append(f"| {k} | {_p(cs['cagr'])} | {_p(cs['maxdd'])} | {_f(cs['sharpe'])} | {_p(x21['med'])} | "
                  f"{_p(x63['med'])} | {_p(x63['p10'])} | {_w(x63['pos'])} | {_p(x126['med'])} |")
    a, b = rr['selected sleeve'], rr['momentum ₹1.5L']
    beats = _ok(a['med']) and _ok(b['med']) and a['med'] > b['med'] and a['p10'] > b['p10']
    md += ['', f"Short run (63-session median and 10th percentile both above momentum's): "
               f"**{'beats' if beats else 'does not beat'} momentum**.", '',
           '| year (Jul-Jun) | sleeve | momentum ₹1.5L | book | sleeve trades | sleeve net ₹ |', '|---|---|---|---|---|---|']
    for y in HO.years({'s': curves['selected sleeve'], 'm': curves['momentum ₹1.5L'],
                       'b': curves['book: mom ₹1L + sleeve']}, t, G.dates[conf['j']]):
        md.append(f"| {y['label']} | {_p(y['s'])} | {_p(y['m'])} | {_p(y['b'])} | {_n(y['n'])} | {y['net']:+,.0f} |")
    return md


def _ok(x):
    return x is not None and np.isfinite(x)


def _z(x):
    return x if _ok(x) else -np.inf


def _p(v):
    return '—' if not _ok(v) else f'{v * 100:+.1f}%'


def _pp(v):
    return '—' if not _ok(v) else f'{v * 100:+.2f}%'


def _f(v):
    if v is not None and v == np.inf:
        return '∞'
    return '—' if not _ok(v) else f'{v:.2f}'


def _w(v):
    return '—' if not _ok(v) else f'{v * 100:.0f}%'


def _n(n):
    return f'{n} ⚠' if n < MIN_JUDGE else str(n)


def _save(out_dir, md, conf):
    with open(os.path.join(out_dir, 'SWING_LAB3.md'), 'w') as fh:
        fh.write(md + '\n')
    if conf is not None:
        try:
            conf['trades'].to_csv(os.path.join(out_dir, 'swing_lab3_confirm_trades.csv'), index=False)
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
