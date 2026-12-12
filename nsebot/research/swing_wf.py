"""Swing walk-forward — does the S5 swing revival earn a place in the book?

    python -m nsebot.research.swing_wf --out research_results

PRE-REGISTERED — written and committed before any result was seen. No
parameter below, of the S5 signal, its exits, its sizing, the conviction
tiers or the risk governor, was fitted to data: every one was fixed from
first principles or carried over unchanged from earlier rounds before this
study first ran. Nothing in this study chooses a parameter. Each yearly fold
is therefore out of sample for S5's own parameters (not for S4b's 8%-in-3-
sessions dip trigger, which round 2 selected on Aug 2023 onward data).

Books, each ₹1,50,000, run on the same data with the same costs:
  A0   BASELINE — today's live book: momentum B4 (12-1 momentum, top 10,
       rebalanced every 5 sessions, held while in the top 30) on ₹1,50,000.
  A1   SWING, TECHNICAL ONLY — momentum B4 on ₹1,00,000 + S5 on ₹50,000.
       No sentiment, no governor. Swing never opens a name the momentum
       sleeve holds or is buying that session (momentum has priority).
  A2   SWING + SENTIMENT + RISK GOVERNOR — A1 with a sentiment provider and
       the RiskGovernor on the whole book (₹1,50,000 / floor ₹1,40,000 /
       hard floor ₹1,32,000; 3 cycles x 5 sessions; recovery halves swing
       risk and admits A+ only; a kill halts swing entries and momentum
       buys, never sales). Historical sentiment cannot be scored honestly
       — no free, dated news archive exists — so the provider is neutral
       for every reading. Neutral readings leave every conviction tier
       unchanged (risk/conviction.py), so A2 differs from A1 ONLY through
       the governor. Sentiment's own value is not measured here; it starts
       accumulating in the live point-in-time log.
  A2s  as A2, but a kill halts the swing sleeve only. Reported for the
       owner's decision on what the kill switch should cover; not judged.
  REF  S4b as deployed until Nov 2026, swing sleeve alone on ₹50,000. Not
       judged; for comparison with the design it replaces.

The swing sleeve runs through the live SwingEngine one session at a time —
the same signal code, conviction tiers, fixed-fractional sizer and cost
gate, allocator, exits, loss-streak breaker, drawdown latch, regime dial
and PaperBroker (next-open fills, 5 bps slippage a side, NSE tick sizes,
Zerodha CNC charges: STT 0.1% both legs, stamp, exchange, SEBI, GST, DP).
Momentum runs in the research rotation simulator that matched the live
engine trade for trade (tests/test_momentum.py), with the same charges, 5
bps slippage a side and no fills on circuit-locked bars. Prices are
corporate-action-adjusted (diagnosis.adjusted); eligibility uses raw bars.
Momentum uses rebalance phase 0 in every arm, so the arms are paired.

Swing universes:
  U1  PRIMARY: universe.SWING_UNIVERSE, the 260 names the live sleeve
      trades. Today's list applied to 2018 — survivorship bias, which
      flatters a dip buyer.
  U2  ROBUSTNESS: every NSE stock (EQ, BE, BZ) that ever passes the ₹5 cr /
      ₹50 liquidity rule. Names outside the sector map count as their own
      sector here (the live map would lump them into one 'OTHER' bucket).
      Delisted companies are still missing.

Windows:
  FULL     2 Jul 2018 to the latest bar, one continuous book per arm.
  EARLY    Jul 2018 – Jul 2023 and LATE Aug 2023 – latest, sliced from FULL
           (trades by exit date).
  FOLDS    walk-forward: a fresh ₹1,50,000 book on the first session of each
           July 2018 ... 2025, run to the next 30 June (the last to the
           latest bar). The governor starts afresh in every fold.
  Sensitivity (reported, never used to choose): 15 bps slippage a side on
  both sleeves; S5's initial stop at 2.0 and 3.0 x ATR instead of 2.5.

Measures: final value, net return, CAGR, max drawdown, Sharpe and Sortino
(daily, annualised, zero risk-free rate), and for each sleeve's closed
trades: count, win rate, profit factor (gross wins / gross losses, after
costs), average holding period in sessions, mean net R and its t-statistic,
charges paid. A trade count under 30 is flagged as too few to judge.

PROMOTION GATE for S5 (all must hold; the S5 sleeve in A1, U1, unless said):
  G1 trades     >= 100 closed trades in FULL, >= 30 in EARLY and in LATE
  G2 edge       mean net R > 0 with t >= 2.0 in FULL; and mean net R > 0 on
                U2 in FULL
  G3 stability  net P&L > 0 in EARLY and in LATE; and > 0 in at least 5 of
                the 8 folds
  G4 hurdle     sleeve CAGR in FULL above 6.5% (a liquid fund)
  G5 drawdown   sleeve max drawdown in FULL shallower than 20%
  G6 costs      mean net R still > 0 at 15 bps slippage a side
  G7 book       A1's max drawdown no deeper than A0's AND A1's Sharpe at
                least A0's minus 0.10, in FULL
  NOT JUDGED    fewer than 70% of the listed symbols return data.
A PASS does not move money. Swing stays a shadow sleeve (state/sleeves.json)
until it also has >= 40 closed shadow trades with positive mean net R, and
the owner edits state/sleeves.json to give it capital. A FAIL keeps it in
shadow, still logging sentiment forward, and names the rules that failed.

The governor is a capital-preservation rule, not a return source, and it is
mandated by the owner; it is not gated. The report states its cost: how
often it entered recovery and killed, and A2 against A1 fold by fold.

Known limits, stated up front: delisted stocks are missing and U1 is
today's list, both flattering a dip buyer; 2023 onward is where S4b's dip
trigger was selected, so LATE is not clean for S5's pullback rule; one
momentum phase only; adjusted prices sit below the historical prints, so the
₹50 price floor binds slightly more often early on; the governor's rupee
levels only make sense from a ₹1,50,000 start, so FULL's governor arm is
dominated by the first breach and the folds carry its evidence.
"""

import argparse
import contextlib
import dataclasses
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

from ..broker.paper import PaperBroker
from ..config import BotConfig, GovernorConfig, swing_pullback_config
from ..costs import DEFAULT_CHARGES
from ..engine import swing as swing_module
from ..engine.market_view import DailyMarket
from ..engine.swing import SwingEngine
from ..ledger import Ledger
from ..risk.governor import RiskGovernor
from ..sentiment import NeutralProvider
from ..signals import PullbackSignalEngine, ReversionSignalEngine
from ..universe import SECTOR_MAP, SWING_UNIVERSE
from .diagnosis import adjusted, ca_events, rotate, scores
from .experiments import Panel, locked_bars
from .phase5 import FETCH_START, fetch_range
from .phase5b import MIN_RESOLVED, ever_eligible

logger = logging.getLogger(__name__)

CAPITAL, MOM_CAPITAL, SWING_CAPITAL = 150_000.0, 100_000.0, 50_000.0
SLIP_BPS, STRESS_BPS = 5.0, 15.0
START, SPLIT = pd.Timestamp('2018-07-02'), pd.Timestamp('2023-08-01')
FOLD_YEARS = tuple(range(2018, 2026))
STOP_SENSITIVITY = (2.0, 3.0)
TOP_N, BAND, EVERY = 10, 30, 5
MIN_JUDGE = 30                        # fewer closed trades than this: too few to judge

# The pre-registered gate.
MIN_TRADES, MIN_TRADES_HALF = 100, 30
MIN_T = 2.0
MIN_POS_FOLDS = 5
HURDLE = 0.065
MAX_SLEEVE_DD = 0.20
SHARPE_SLACK = 0.10


# ═════════════════════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════════════════════
def frames_from_panel(Q, P, symbols):
    """Daily OHLCV frames on adjusted prices (volume raw), for the swing engine."""
    col = {s: j for j, s in enumerate(P.symbols)}
    out = {}
    for s in symbols:
        j = col.get(s)
        if j is None:
            continue
        df = pd.DataFrame({'datetime': P.dates, 'open': Q.a['open'][:, j], 'high': Q.a['high'][:, j],
                           'low': Q.a['low'][:, j], 'close': Q.a['close'][:, j], 'volume': P.a['volume'][:, j]})
        df = df.dropna(subset=['open', 'high', 'low', 'close']).reset_index(drop=True)
        df['volume'] = df['volume'].fillna(0.0)
        if len(df) >= 30:
            out[s] = df
    return out


class IndexedMarket(DailyMarket):
    """DailyMarket that remembers, once, which symbols signal on which date,
    so a 1,000-name universe does not scan every symbol every session. The
    signals it returns are exactly DailyMarket.signals' (tests)."""

    def __init__(self, universe, index_df, signal_engine=None, regime=None):
        super().__init__(universe, index_df, signal_engine, regime)
        self.by_date = {}
        for sym, f in self.feats.items():
            for d in f.index[f['signal'].to_numpy(dtype=bool)]:
                self.by_date.setdefault(d, []).append(sym)

    def signals(self, asof):
        syms = self.by_date.get(pd.Timestamp(asof), [])
        return self.engine.signals_from_features({s: self.feats[s] for s in syms}, asof)


@contextlib.contextmanager
def own_sectors():
    """Names outside the sector map count as their own sector (U2 only)."""
    original = swing_module.sector_of
    swing_module.sector_of = lambda s: SECTOR_MAP.get(s, s)
    try:
        yield
    finally:
        swing_module.sector_of = original


# ═════════════════════════════════════════════════════════════════════════════
# Sleeves
# ═════════════════════════════════════════════════════════════════════════════
def momentum(Q, score, liquid, capital, start_i, slip_bps, locks, halt_from=None):
    """B4 from session start_i (no buys before it) -> (equity Series, held log)."""
    buy_ok, sell_ok = locks
    m = score.copy()
    m[:start_i] = np.nan
    bf = None
    if halt_from is not None:
        bf = np.ones(liquid.shape, dtype=bool)
        bf[halt_from:] = False
    eq, _, held = rotate(Q, m, liquid, n=TOP_N, band=BAND, every=EVERY, capital=capital, buy_ok=buy_ok,
                         sell_ok=sell_ok, buy_filter=bf, log=True, slippage_bps=slip_bps)
    return eq, held


def momentum_trades(Q, held, dates, start_i, end_i, slip_bps):
    """Closed momentum round trips inside [start_i, end_i] from the held log:
    entry at the open of the first session held, exit at the open after the
    last, with slippage and Zerodha CNC charges."""
    o = Q.a['open']
    slip = slip_bps / 1e4
    rows = []
    h = held > 0
    for j in np.flatnonzero(h[start_i:end_i + 1].any(axis=0)):
        col = h[:, j]
        t = start_i
        while t <= end_i:
            if not col[t]:
                t += 1
                continue
            s = t
            while t + 1 <= end_i and col[t + 1]:
                t += 1
            e = t
            t += 1
            if s == start_i or e + 1 > end_i or not np.isfinite(o[e + 1, j]):
                continue                      # opened before the window or still open at its end
            q = int(held[s, j])
            buy, sell = q * o[s, j] * (1 + slip), q * o[e + 1, j] * (1 - slip)
            fee = DEFAULT_CHARGES.cnc(buy, sell)
            rows.append({'entry_time': dates[s], 'exit_time': dates[e + 1], 'net_pnl': sell - buy - fee,
                         'costs': fee, 'bars_held': e + 1 - s, 'net_r': np.nan})
    return pd.DataFrame(rows, columns=['entry_time', 'exit_time', 'net_pnl', 'costs', 'bars_held', 'net_r'])


def lock_fn(held, P):
    """asof -> symbols momentum holds that session or bought at its close."""
    pos = {d: i for i, d in enumerate(P.dates)}
    syms = np.array(P.symbols)

    def locked(asof):
        i = pos.get(pd.Timestamp(asof))
        if i is None:
            return set()
        m = held[i] > 0
        if i + 1 < len(held):
            m = m | (held[i + 1] > 0)
        return set(syms[m])
    return locked


def governor_for(mom_eq, cfg):
    """A fresh governor fed the whole book: momentum's mark + the swing
    sleeve's. Returns (governor, callback, events) — every regime change as
    (session, event, book equity)."""
    gov = RiskGovernor(cfg)
    marks = mom_eq.to_dict()
    events = []

    def observe(asof, swing_equity):
        asof = pd.Timestamp(asof)
        m = marks.get(asof)
        if m is None or not np.isfinite(m):
            m = float(mom_eq.loc[:asof].dropna().iloc[-1])
        d = gov.observe(str(asof.date()), float(m) + float(swing_equity))
        if d.event:
            events.append((str(asof.date()), d.event, round(d.equity, 2)))
        return d
    return gov, observe, events


def swing_run(market, cfg, capital, dates, slip_bps, locks=None, governor=None):
    """The live SwingEngine over `dates` -> (equity Series, closed trades, info)."""
    root = tempfile.mkdtemp(prefix='swing_wf_')
    try:
        L = Ledger(root, 'swing', capital)
        sentiment = (NeutralProvider('disabled', 'no dated news archive: neutral in every backtest')
                     if cfg.swing_strategy in ('pullback', 'leader', 'earnings') else None)
        eng = SwingEngine(cfg, PaperBroker(slippage_bps=slip_bps), L, workdir=root, log=lambda m: None,
                          sentiment=sentiment, governor=governor, exclude=locks)
        declined = {}
        for d in dates:
            rep = eng.run(market, d)
            for _, why in rep.get('declined', []) or []:
                key = str(why).split(' (')[0].split(':')[0][:48]
                declined[key] = declined.get(key, 0) + 1
        h = L.equity_history()
        eq = pd.Series(h['equity'].astype(float).to_numpy(), index=pd.to_datetime(h['session'])) if len(h) \
            else pd.Series(dtype=float)
        trades = L.closed_trades().copy()
        if len(trades):
            trades['exit_time'] = pd.to_datetime(trades['exit_time'])
        info = {'declined': declined, 'latched': bool((L.state.get('breakers') or {}).get('latched'))}
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return eq, trades, info


# ═════════════════════════════════════════════════════════════════════════════
# Measures
# ═════════════════════════════════════════════════════════════════════════════
def curve_stats(eq):
    eq = pd.Series(eq).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return {'final': float(eq.iloc[-1]) if len(eq) else np.nan, 'ret': np.nan, 'cagr': np.nan,
                'maxdd': np.nan, 'sharpe': np.nan, 'sortino': np.nan}
    r = eq.pct_change().dropna()
    yrs = len(r) / 252.0
    sd = r.std()
    down = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2))
    return {'final': float(eq.iloc[-1]), 'ret': float(eq.iloc[-1] / eq.iloc[0] - 1),
            'cagr': float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 else np.nan,
            'maxdd': float((eq / eq.cummax() - 1).min()),
            'sharpe': float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
            'sortino': float(r.mean() / down * np.sqrt(252)) if down > 0 else np.nan}


def trade_stats(t):
    if t is None or len(t) == 0:
        return {'n': 0, 'win': np.nan, 'pf': np.nan, 'hold': np.nan, 'mean_r': np.nan, 't': np.nan,
                'net': 0.0, 'costs': 0.0}
    net = pd.to_numeric(t['net_pnl'], errors='coerce').fillna(0.0)
    r = pd.to_numeric(t['net_r'], errors='coerce').dropna()
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    t_stat = float(r.mean() / (r.std() / np.sqrt(len(r)))) if len(r) > 1 and r.std() > 0 else np.nan
    return {'n': int(len(t)), 'win': float((net > 0).mean()),
            'pf': float(gains / losses) if losses > 0 else np.inf,
            'hold': float(pd.to_numeric(t['bars_held'], errors='coerce').mean()),
            'mean_r': float(r.mean()) if len(r) else np.nan, 't': t_stat, 'net': float(net.sum()),
            'costs': float(pd.to_numeric(t['costs'], errors='coerce').fillna(0.0).sum())}


def between(t, a, b):
    if t is None or len(t) == 0:
        return t
    x = pd.to_datetime(t['exit_time'])
    return t[(x >= a) & (x < b)]


def decide(m):
    """The pre-registered gate. `m` holds the measured numbers; returns
    (passed, [(rule, ok, detail)])."""
    rows = []
    s, e, l_ = m['full'], m['early'], m['late']
    rows.append(('G1 trades', s['n'] >= MIN_TRADES and e['n'] >= MIN_TRADES_HALF and l_['n'] >= MIN_TRADES_HALF,
                 f"{s['n']} closed (EARLY {e['n']}, LATE {l_['n']}); needs {MIN_TRADES} and {MIN_TRADES_HALF} each"))
    rows.append(('G2 edge', _gt(s['mean_r'], 0) and _ge(s['t'], MIN_T) and _gt(m['u2']['mean_r'], 0),
                 f"mean net R {_r(s['mean_r'])} (t {_f(s['t'])}); U2 mean net R {_r(m['u2']['mean_r'])}"))
    pos = sum(1 for f in m['folds'] if f > 0)
    rows.append(('G3 stability', e['net'] > 0 and l_['net'] > 0 and pos >= MIN_POS_FOLDS,
                 f"net ₹{e['net']:+,.0f} EARLY, ₹{l_['net']:+,.0f} LATE; positive in {pos} of "
                 f"{len(m['folds'])} folds (needs {MIN_POS_FOLDS})"))
    rows.append(('G4 hurdle', _gt(m['sleeve']['cagr'], HURDLE),
                 f"sleeve CAGR {_p(m['sleeve']['cagr'])} vs {HURDLE:.1%}"))
    rows.append(('G5 drawdown', _gt(m['sleeve']['maxdd'], -MAX_SLEEVE_DD),
                 f"sleeve max DD {_p(m['sleeve']['maxdd'])} vs -{MAX_SLEEVE_DD:.0%}"))
    rows.append(('G6 costs', _gt(m['stress']['mean_r'], 0),
                 f"mean net R at {STRESS_BPS:.0f} bps slippage {_r(m['stress']['mean_r'])}"))
    a0, a1 = m['a0'], m['a1']
    rows.append(('G7 book', _ge(a1['maxdd'], a0['maxdd']) and _ge(a1['sharpe'], a0['sharpe'] - SHARPE_SLACK),
                 f"A1 max DD {_p(a1['maxdd'])} vs A0 {_p(a0['maxdd'])}; Sharpe {_f(a1['sharpe'])} vs "
                 f"A0 {_f(a0['sharpe'])} - {SHARPE_SLACK}"))
    return all(ok for _, ok, _ in rows), rows


def _gt(x, y):
    return x is not None and np.isfinite(x) and x > y


def _ge(x, y):
    return x is not None and np.isfinite(x) and np.isfinite(y) and x >= y


def _p(v):
    return '—' if v is None or not np.isfinite(v) else f'{v * 100:+.1f}%'


def _f(v):
    if v is not None and v == np.inf:
        return '∞'
    return '—' if v is None or not np.isfinite(v) else f'{v:.2f}'


def _w(v):
    return '—' if v is None or not np.isfinite(v) else f'{v * 100:.0f}%'


def _r(v):
    return '—' if v is None or not np.isfinite(v) else f'{v:+.3f}R'


def _n(n):
    return f'{n} ⚠' if n < MIN_JUDGE else str(n)


# ═════════════════════════════════════════════════════════════════════════════
# The study
# ═════════════════════════════════════════════════════════════════════════════
class World:
    """Everything built once: panels, momentum score, swing markets."""

    def __init__(self, raw, index_df, primary):
        idx_dates = pd.DatetimeIndex(pd.to_datetime(index_df['datetime']))
        broad = {s: d for s, d in raw.items() if ever_eligible(d)}
        on_index = {s: d[pd.to_datetime(d['datetime']).isin(idx_dates)].reset_index(drop=True)
                    for s, d in broad.items()}
        self.P = Panel({s: d for s, d in on_index.items() if len(d) >= 60})
        self.Q = adjusted(self.P, ca_events(self.P))
        self.score = scores(self.Q, self.P.liquid)['12-1 momentum (B4)']
        self.locks = locked_bars(self.P)
        self.index_df = index_df
        self.dates = self.P.dates
        self.n_broad = len(broad)
        self.u1 = frames_from_panel(self.Q, self.P, [s for s in primary if s in set(self.P.symbols)])
        self.u2 = frames_from_panel(self.Q, self.P, self.P.symbols)
        self._markets = {}

    def market(self, which, cfg):
        key = (which, cfg.swing_strategy, dataclasses.astuple(cfg.pullback), dataclasses.astuple(cfg.reversion))
        if key not in self._markets:
            frames = self.u1 if which == 'U1' else self.u2
            engine = (PullbackSignalEngine(cfg.pullback) if cfg.swing_strategy == 'pullback'
                      else ReversionSignalEngine(cfg.reversion))
            logger.info(f'  building {which} {cfg.swing_strategy} market over {len(frames)} symbols')
            self._markets[key] = IndexedMarket(frames, self.index_df, engine)
        return self._markets[key]

    def span(self, a, b):
        """Session indices [i, j] of the panel for dates in [a, b)."""
        d = self.dates
        i = int(d.searchsorted(a))
        j = int(d.searchsorted(b)) - 1
        return i, min(j, len(d) - 1)


def book(world, start, end, slip_bps=SLIP_BPS, universe='U1', cfg=None, governed=True):
    """One window of every arm: A0, A1, A2, A2s. Returns curves, trades, governor."""
    cfg = cfg or swing_pullback_config()
    i, j = world.span(start, end)
    dates = world.dates[i:j + 1]
    mkt = world.market(universe, cfg)
    sess = [d for d in mkt.dates if dates[0] <= d <= dates[-1]]
    a0, held0 = momentum(world.Q, world.score, world.P.liquid, CAPITAL, i, slip_bps, world.locks)
    m1, held1 = momentum(world.Q, world.score, world.P.liquid, MOM_CAPITAL, i, slip_bps, world.locks)
    ctx = own_sectors() if universe == 'U2' else contextlib.nullcontext()
    with ctx:
        s1, t1, info1 = swing_run(mkt, cfg, SWING_CAPITAL, sess, slip_bps, locks=lock_fn(held1, world.P))
        out = {'dates': dates, 'A0': a0.loc[dates], 'mom1': m1.loc[dates], 'swing1': s1, 'trades1': t1,
               'info1': info1, 'mtr0': momentum_trades(world.Q, held0, world.dates, i, j, slip_bps),
               'mtr1': momentum_trades(world.Q, held1, world.dates, i, j, slip_bps)}
        out['A1'] = _join(out['mom1'], s1, dates)
        if governed:
            # As pre-registered and run on 11 Dec 2026: a kill halts momentum buys too. The live
            # default is now swing-only; A2s measures that.
            gov, observe, events = governor_for(m1, GovernorConfig(kill_halts=('swing', 'momentum')))
            s2, t2, info2 = swing_run(mkt, cfg, SWING_CAPITAL, sess, slip_bps, locks=lock_fn(held1, world.P),
                                      governor=observe)
            st = gov.state()
            m2 = m1
            if st['killed_on']:
                k = int(world.dates.searchsorted(pd.Timestamp(st['killed_on'])))
                m2, _ = momentum(world.Q, world.score, world.P.liquid, MOM_CAPITAL, i, slip_bps, world.locks,
                                 halt_from=k)
            out.update({'swing2': s2, 'trades2': t2, 'info2': info2, 'gov': st, 'gov_events': events,
                        'A2': _join(m2.loc[dates], s2, dates), 'A2s': _join(out['mom1'], s2, dates)})
    return out


def _join(mom, swing, dates):
    s = swing.reindex(dates).ffill().fillna(SWING_CAPITAL) if len(swing) else pd.Series(SWING_CAPITAL, index=dates)
    return mom.reindex(dates).ffill() + s


def governor_events(out):
    st, ev = out['gov'], out.get('gov_events') or []
    return {'killed_on': st.get('killed_on'), 'kill_reason': st.get('kill_reason'),
            'recoveries': sum(1 for _, e, _ in ev if e == 'entered recovery'),
            'recovered': sum(1 for _, e, _ in ev if e == 'recovered'), 'regime': st.get('regime'), 'events': ev}


def run(out_dir, fetch=None, get_list=None, primary=None):
    from ..listing import nse_equities
    from ..universe import INDEX_SYMBOL

    fetch = fetch or fetch_range
    primary = list(primary or SWING_UNIVERSE)
    os.makedirs(out_dir, exist_ok=True)
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    symbols, note = (get_list or (lambda: nse_equities(os.path.join(out_dir, 'nse_equity_list.json'))))()
    symbols = list(dict.fromkeys(list(symbols) + primary))
    logger.info(f'fetching {len(symbols)} symbols from {FETCH_START}')
    raw = fetch(symbols, FETCH_START, end)
    index_df = fetch([INDEX_SYMBOL], FETCH_START, end)[INDEX_SYMBOL]
    resolved = len(raw) / max(len(symbols), 1)
    world = World(raw, index_df, primary)
    last = world.dates[-1]
    logger.info(f'panel {len(world.P.symbols)} symbols x {len(world.dates)} sessions; U1 {len(world.u1)}, '
                f'U2 {len(world.u2)}')

    s5 = swing_pullback_config()
    logger.info('FULL window')
    full = book(world, START, last + pd.Timedelta(days=1))
    logger.info('FULL window on U2')
    full_u2 = book(world, START, last + pd.Timedelta(days=1), universe='U2', governed=False)
    logger.info('FULL window at 15 bps')
    stress = book(world, START, last + pd.Timedelta(days=1), slip_bps=STRESS_BPS, governed=False)
    sens = {}
    for mult in STOP_SENSITIVITY:
        logger.info(f'FULL window, stop {mult} x ATR')
        cfg = dataclasses.replace(s5, pullback=dataclasses.replace(s5.pullback, stop_atr_mult=mult))
        sens[mult] = book(world, START, last + pd.Timedelta(days=1), cfg=cfg, governed=False)
    logger.info('S4b reference')
    s4b = BotConfig()
    i, j = world.span(START, last + pd.Timedelta(days=1))
    ref_mkt = world.market('U1', s4b)
    ref_eq, ref_tr, _ = swing_run(ref_mkt, s4b, SWING_CAPITAL,
                                  [d for d in ref_mkt.dates if world.dates[i] <= d <= world.dates[j]], SLIP_BPS)
    folds = []
    for y in FOLD_YEARS:
        a, b = pd.Timestamp(f'{y}-07-01'), pd.Timestamp(f'{y + 1}-07-01')
        if a > last:
            continue
        logger.info(f'fold {y}-{y + 1}')
        folds.append((f'{y}-{str(y + 1)[2:]}', book(world, a, min(b, last + pd.Timedelta(days=1)))))

    md = report(world, note, resolved, len(symbols), last, full, full_u2, stress, sens, ref_eq, ref_tr, folds)
    _save(out_dir, md, full)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def report(world, note, resolved, n_listed, last, full, full_u2, stress, sens, ref_eq, ref_tr, folds):
    early_end = SPLIT
    t1 = full['trades1']
    sleeve = curve_stats(full['swing1'])
    m = {'full': trade_stats(t1), 'early': trade_stats(between(t1, START, early_end)),
         'late': trade_stats(between(t1, early_end, last + pd.Timedelta(days=1))),
         'u2': trade_stats(full_u2['trades1']), 'stress': trade_stats(stress['trades1']), 'sleeve': sleeve,
         'a0': curve_stats(full['A0']), 'a1': curve_stats(full['A1']),
         'folds': [trade_stats(f['trades1'])['net'] for _, f in folds]}
    judged = resolved >= MIN_RESOLVED
    passed, rows = decide(m)

    md = ['# Swing walk-forward — S5 + sentiment + risk governor against the momentum-only book', '',
          '**Pre-registered** (module docstring, committed before this run). '
          f'Universe list: {note}; {resolved:.0%} of {n_listed} symbols returned data; '
          f'{world.n_broad} ever liquid. Swing U1 = {len(world.u1)} names (the live list), '
          f'U2 = {len(world.u2)}. Data to {last.date()}. Every fill pays Zerodha CNC charges and '
          f'{SLIP_BPS:.0f} bps slippage a side; next-open fills; corporate-action-adjusted prices.', '',
          '> **Sentiment is neutral in every row.** No dated historical news archive exists, so A2 '
          'measures the governor only. Sentiment\'s value is unmeasured until the live point-in-time '
          'log has enough trades.', '']
    if not judged:
        md += [f'**NOT JUDGED: only {resolved:.0%} of listed symbols returned data (needs '
               f'{MIN_RESOLVED:.0%}).**', '']

    md += ['## 1 · The three books, FULL window (2 Jul 2018 → latest)', '',
           '| book | final ₹ | net return | CAGR | max DD | Sharpe | Sortino | swing trades | swing win | '
           'swing PF | swing avg hold | momentum trades | momentum win | momentum avg hold |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    mt0, mt1 = trade_stats(full['mtr0']), trade_stats(full['mtr1'])
    arms = [('A0 baseline: momentum ₹1.5L', full['A0'], None, mt0),
            ('A1 momentum ₹1.0L + S5 ₹0.5L (technical only)', full['A1'], full['trades1'], mt1),
            ('A2 A1 + sentiment (neutral) + governor', full['A2'], full['trades2'], mt1),
            ('A2s as A2, kill halts swing only (not judged)', full['A2s'], full['trades2'], mt1)]
    for name, eq, tr, mt in arms:
        c, t = curve_stats(eq), trade_stats(tr)
        md.append(f"| {name} | ₹{c['final']:,.0f} | {_p(c['ret'])} | {_p(c['cagr'])} | {_p(c['maxdd'])} | "
                  f"{_f(c['sharpe'])} | {_f(c['sortino'])} | "
                  + (f"{_n(t['n'])} | {_w(t['win'])} | {_f(t['pf'])} | {_f(t['hold'])} | " if tr is not None
                     else '— | — | — | — | ')
                  + f"{mt['n']} | {_w(mt['win'])} | {_f(mt['hold'])} |")
    g = governor_events(full)
    md += ['', f"Governor in FULL: {g['recoveries']} recovery entr{'y' if g['recoveries'] == 1 else 'ies'} "
               f"({g['recovered']} recovered); "
               + (f"KILLED on {g['killed_on']} — {g['kill_reason']}. A2 holds no new positions after that "
                  'date (a human reset would be needed; the backtest never resets)'
                  if g['killed_on'] else 'never killed') + '.', '']

    md += ['## 2 · Sub-windows of the same FULL run', '',
           '| book | window | net return | CAGR | max DD | Sharpe | Sortino |', '|---|---|---|---|---|---|---|']
    for name, key in (('A0', 'A0'), ('A1', 'A1'), ('A2', 'A2')):
        for wname, a, b in (('EARLY Jul 2018–Jul 2023', START, SPLIT),
                            ('LATE Aug 2023–latest', SPLIT, last + pd.Timedelta(days=1))):
            c = curve_stats(full[key].loc[a:b - pd.Timedelta(days=1)])
            md.append(f"| {name} | {wname} | {_p(c['ret'])} | {_p(c['cagr'])} | {_p(c['maxdd'])} | "
                      f"{_f(c['sharpe'])} | {_f(c['sortino'])} |")
    md.append('')

    md += ['## 3 · The swing sleeve on its own (₹50,000)', '',
           '| sleeve | trades | win | PF | mean net R | t | avg hold | net ₹ | charges ₹ | CAGR | max DD |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    sleeves = [('S5, U1, A1 (judged)', full['swing1'], full['trades1']),
               ('S5, U1, EARLY', None, between(t1, START, SPLIT)),
               ('S5, U1, LATE', None, between(t1, SPLIT, last + pd.Timedelta(days=1))),
               ('S5, U1, under the governor (A2)', full['swing2'], full['trades2']),
               ('S5, U2 every liquid NSE name', full_u2['swing1'], full_u2['trades1']),
               (f'S5, U1, {STRESS_BPS:.0f} bps slippage', stress['swing1'], stress['trades1'])]
    sleeves += [(f'S5, U1, stop {k} x ATR (sensitivity)', v['swing1'], v['trades1']) for k, v in sens.items()]
    sleeves += [('S4b as deployed until Nov 2026 (reference)', ref_eq, ref_tr)]
    for name, eq, tr in sleeves:
        t = trade_stats(tr)
        c = curve_stats(eq) if eq is not None else {'cagr': np.nan, 'maxdd': np.nan}
        md.append(f"| {name} | {_n(t['n'])} | {_w(t['win'])} | {_f(t['pf'])} | {_r(t['mean_r'])} | "
                  f"{_f(t['t'])} | {_f(t['hold'])} | {t['net']:+,.0f} | {t['costs']:,.0f} | {_p(c['cagr'])} | "
                  f"{_p(c['maxdd'])} |")
    md += ['', f'_⚠ fewer than {MIN_JUDGE} closed trades: too few to judge. t is the mean net R over its '
               'standard error._', '']
    if len(t1):
        md += ['Exit reasons (S5, U1, A1):', '', '| exit | trades | net ₹ | mean net R | avg hold |',
               '|---|---|---|---|---|']
        for reason, grp in t1.groupby(t1['exit_reason'].astype(str).str.split(':').str[0]):
            md.append(f"| {reason} | {len(grp)} | {grp['net_pnl'].sum():+,.0f} | "
                      f"{_r(pd.to_numeric(grp['net_r'], errors='coerce').mean())} | "
                      f"{pd.to_numeric(grp['bars_held'], errors='coerce').mean():.1f} |")
        tiers = t1['trigger'].astype(str).str.split('|').str[1].fillna('—')
        md += ['', '| conviction tier | trades | net ₹ | mean net R |', '|---|---|---|---|']
        for tier, grp in t1.groupby(tiers):
            md.append(f"| {tier} | {_n(len(grp))} | {grp['net_pnl'].sum():+,.0f} | "
                      f"{_r(pd.to_numeric(grp['net_r'], errors='coerce').mean())} |")
        md.append('')
    dec = full['info1']['declined']
    if dec:
        top = sorted(dec.items(), key=lambda kv: -kv[1])[:8]
        md += ['Signals declined (S5, U1, A1, FULL): ' + '; '.join(f'{k} ×{v}' for k, v in top) + '.', '']

    md += ['## 4 · Walk-forward folds: a fresh ₹1,50,000 book every July', '',
           '| fold | A0 return | A1 return | A2 return | A0 max DD | A1 max DD | A2 max DD | swing trades | '
           'swing net ₹ | swing mean R | governor | flags |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    a2_better = kills = 0
    for name, f in folds:
        c0, c1, c2 = curve_stats(f['A0']), curve_stats(f['A1']), curve_stats(f['A2'])
        t = trade_stats(f['trades1'])
        ge = governor_events(f)
        kills += bool(ge['killed_on'])
        a2_better += _gt(c2['ret'], c1['ret'])
        gtxt = (f"killed {ge['killed_on']}" if ge['killed_on'] else
                f"{ge['recoveries']} recover{'y' if ge['recoveries'] == 1 else 'ies'}" if ge['recoveries']
                else 'normal')
        flags = []
        if _gt(c0['ret'], c1['ret']):
            flags.append('A1 < A0')
        if t['net'] <= 0:
            flags.append('swing lost' if t['n'] else 'no swing trades')
        if t['n'] < MIN_JUDGE:
            flags.append('too few trades')
        md.append(f"| {name} | {_p(c0['ret'])} | {_p(c1['ret'])} | {_p(c2['ret'])} | {_p(c0['maxdd'])} | "
                  f"{_p(c1['maxdd'])} | {_p(c2['maxdd'])} | {t['n']} | {t['net']:+,.0f} | {_r(t['mean_r'])} | "
                  f"{gtxt} | {', '.join(flags) or '—'} |")
    md += ['', f'Governor across folds: killed in {kills} of {len(folds)}; A2 beat A1 in {a2_better} of '
               f'{len(folds)}. Kills halt momentum buys too; A2s (swing-only halts) is in section 1.', '']

    md += ['## 5 · Promotion gate (pre-registered)', '', '| rule | result | measured |', '|---|---|---|']
    md += [f"| {r} | {'✅' if ok else '❌'} | {d} |" for r, ok, d in rows]
    verdict = ('NOT JUDGED' if not judged else 'PASS' if passed else 'FAIL')
    md += ['', f'**Verdict: {verdict}.** ' + (
        'S5 may move from shadow to a ₹50,000 paper allocation only after >= 40 closed shadow trades with '
        'positive mean net R AND the owner\'s edit of state/sleeves.json.' if passed and judged else
        'S5 stays a shadow sleeve: it keeps running on notional capital and logging sentiment, and no money '
        'moves.'), '',
        '## 6 · Limits', '',
        '- Delisted companies are missing and U1 is today\'s list: both flatter a dip buyer, so a pass is weak '
        'evidence and a fail is strong evidence.',
        '- LATE (Aug 2023 onward) is where S4b\'s dip trigger was selected; S5 inherits that trigger.',
        '- Sentiment is neutral throughout: A2 − A1 is the governor alone.',
        '- One momentum rebalance phase; momentum fills are simulated (matched to the live engine in tests).',
        '- The governor\'s absolute rupee levels apply from a ₹1,50,000 start; the folds, not FULL, show how '
        'often it fires.', '']
    return '\n'.join(md)


def _save(out_dir, md, full):
    with open(os.path.join(out_dir, 'SWING_WF.md'), 'w') as fh:
        fh.write(md + '\n')
    try:
        pd.DataFrame({k: full[k] for k in ('A0', 'A1', 'A2', 'A2s')}).to_csv(os.path.join(out_dir, 'swing_wf_books.csv'))
        full['trades1'].to_csv(os.path.join(out_dir, 'swing_wf_trades.csv'), index=False)
    except (KeyError, OSError) as e:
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
