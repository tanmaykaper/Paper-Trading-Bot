"""Swing holdout — the one confirmatory run of L1 on data the lab never saw.

    python -m nsebot.research.swing_holdout --out research_results

PRE-REGISTERED. Written and committed before any bar after 30 Jun 2022 was
looked at for this design. It runs once. Whatever it says is the answer: no
parameter changes and re-runs on this window. A run whose data coverage is
below MIN_COVERAGE is VOID and prints nothing but the coverage — a data
failure, re-run allowed, the seal intact.

WHAT IS TESTED. L1, the leader pullback, exactly as the swing lab's
selection rule chose it on discovery data (Jul 2017 - Jun 2022, rounds 1-2,
runs 48792210532 and 48795979332; 60 configurations tried in all, so the
discovery t of 2.46 is weak evidence and this run is the test):
  entry    a stock in the top 10% of liquid NSE stocks by 12-1 momentum whose
           low touches EMA-20 and closes back above it and above EMA-50,
           while the equal-weight market is above its 50-session average;
           best momentum first; fills at the next open
  exit     2.5 x ATR stop (2.5%-10%), or 30 sessions
  book     ₹50,000 sleeve, 1.0% risked a trade, 5 slots, momentum's names
           excluded, Zerodha CNC charges, 5 bps slippage a side
It runs through the LIVE SwingEngine (nsebot/engine/swing.py with
config.swing_leader_config(): its cap stack, the 3-loss half-size breaker,
the 5% daily loss limit, the 25% drawdown latch), with sentiment neutral
(no dated news archive exists) and without the book governor. The lab's own
simulator replays the same design as an implementation check.

WINDOW. Sessions from 1 Jul 2022 to the last bar Yahoo has. Bars from 1 Jul
2020 are fetched only to warm up the 252-session momentum, EMA-200 and the
200-bar eligibility; nothing trades before 1 Jul 2022. Halves split at
1 Jul 2024. Every company on today's NSE list (EQ/BE/BZ) is fetched; one
listed later becomes eligible after 200 bars, as it would have live.

THE GATE (all six, on the live engine at 1.0% risk):
  H1 >= 100 closed trades, >= 30 in each half
  H2 mean net return per trade > 0 with t >= 2.0
  H3 net P&L > 0 in each half
  H4 mean net return per trade > 0 at 15 bps slippage a side
  H5 sleeve max drawdown shallower than 25%, and its 25% latch never fired
  H6 the lab simulator's replay of the same design also nets > 0
PASS makes L1 eligible for capital. Promotion is still the owner's edit of
state/sleeves.json, after the shadow sleeve's forward record
(docs/SWING_REVIVAL.md section 5).

REPORTED, NOT PART OF THE GATE:
  - THE SHORT-RUN QUESTION, defined here before the run: "L1 beats
    momentum in the short run" means the L1 sleeve's median rolling
    63-session return is higher than momentum B4's on ₹1,50,000 AND its
    10th-percentile 63-session return is higher too. Rolling 21/63/126
    -session median, 10th percentile and share positive are shown for the
    L1 sleeve (1.0% and 1.5% risk), momentum on ₹1,50,000 and ₹1,00,000,
    and the book (momentum ₹1,00,000 + L1 ₹50,000)
  - L1 at 1.5% risk a trade (the top of the owner's band)
  - L1 under the book governor (floor ₹1,40,000, hard floor ₹1,32,000,
    kill halts swing only): when it would have stopped L1, and the cost
  - each Jul-Jun year: L1 against momentum, flagged when under 30 trades
  - exit reasons, and how often live and lab took the same trade

Limits: companies delisted since 2022 are missing from today's list
(survivorship: it flatters every long strategy here, momentum included);
sentiment is neutral throughout; fills are next-open paper fills.
"""

import argparse
import dataclasses
import logging
import os
import sys

import numpy as np
import pandas as pd

from ..config import GovernorConfig, swing_leader_config
from ..signals import LeaderPullbackSignalEngine
from . import swing_lab as lab
from .diagnosis import adjusted, ca_events
from .experiments import Panel
from .phase5b import ever_eligible
from .swing_wf import IndexedMarket, curve_stats, frames_from_panel, governor_for, lock_fn, swing_run

logger = logging.getLogger(__name__)

HOLDOUT_FROM = pd.Timestamp('2022-07-01')
FETCH_FROM = '2020-07-01'
MID = pd.Timestamp('2024-07-01')
MIN_COVERAGE = 0.90
SLEEVE, MOM_CAPITAL, BOOK = 50_000.0, 100_000.0, 150_000.0
SLIP_BPS, STRESS_BPS = 5.0, 15.0
RISK_HIGH = 0.015
MIN_TRADES, MIN_HALF, MIN_T, MAX_DD = 100, 30, 2.0, 0.25
MIN_JUDGE = 30
HOLD = 30
TRADE_COLS = lab.TRADE_COLS


# ═════════════════════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════════════════════
def build(raw, index_df):
    idx_dates = pd.DatetimeIndex(pd.to_datetime(index_df['datetime']))
    broad = {s: d for s, d in raw.items() if len(d) and ever_eligible(d)}
    on_index = {s: d[pd.to_datetime(d['datetime']).isin(idx_dates)].reset_index(drop=True) for s, d in broad.items()}
    P = Panel({s: d for s, d in on_index.items() if len(d) >= 60})
    return lab.Lab(P, adjusted(P, ca_events(P)))


def window(F):
    """(first, last) session index of the holdout."""
    i = int(F.dates.searchsorted(HOLDOUT_FROM))
    return i, len(F.dates) - 1


def current_list(out_dir):
    from ..listing import nse_equities
    return nse_equities(os.path.join(out_dir, 'nse_equity_list.json'))


# ═════════════════════════════════════════════════════════════════════════════
# Runs
# ═════════════════════════════════════════════════════════════════════════════
def live_trades(t):
    """The ledger's closed trades in the lab's columns."""
    if t is None or len(t) == 0:
        return pd.DataFrame(columns=TRADE_COLS)
    buy = t['qty'].astype(float) * t['entry_price'].astype(float)
    return pd.DataFrame({'entry_time': pd.to_datetime(t['entry_time']), 'exit_time': pd.to_datetime(t['exit_time']),
                         'symbol': t['symbol'], 'buy_value': buy, 'net_pnl': t['net_pnl'].astype(float),
                         'costs': t['costs'].astype(float), 'bars_held': t['bars_held'].astype(float),
                         'net_ret': t['net_pnl'].astype(float) / buy,
                         'net_r': pd.to_numeric(t['net_r'], errors='coerce'), 'exit_reason': t['exit_reason']})


def measure(curve, trades):
    s = lab.trade_stats(trades)
    x = pd.to_datetime(trades['exit_time']) if len(trades) else pd.Series(dtype='datetime64[ns]')
    a, b = (trades[x < MID], trades[x >= MID]) if len(trades) else (trades, trades)
    out = dict(s, d1=float(a['net_pnl'].sum()) if len(a) else 0.0, d2=float(b['net_pnl'].sum()) if len(b) else 0.0,
               n1=len(a), n2=len(b), **{f'c_{k}': v for k, v in curve_stats(curve).items()})
    for k in (21, 63, 126):
        for kk, v in lab.rolling(curve, k).items():
            out[f'r{k}_{kk}'] = v
    return out


def decide(m, stress, replica, latched):
    rows = [
        ('H1 trades', m['n'] >= MIN_TRADES and m['n1'] >= MIN_HALF and m['n2'] >= MIN_HALF,
         f"{m['n']} closed ({m['n1']} before {MID.date()}, {m['n2']} after); needs {MIN_TRADES}, {MIN_HALF} each"),
        ('H2 edge', _ok(m['mean']) and m['mean'] > 0 and _ok(m['t']) and m['t'] >= MIN_T,
         f"mean net {_pp(m['mean'])} a trade, t {_f(m['t'])} (needs > 0 and t >= {MIN_T})"),
        ('H3 halves', m['d1'] > 0 and m['d2'] > 0, f"net ₹{m['d1']:+,.0f} then ₹{m['d2']:+,.0f}"),
        ('H4 costs', _ok(stress['mean']) and stress['mean'] > 0,
         f"mean net {_pp(stress['mean'])} a trade at {STRESS_BPS:.0f} bps a side"),
        ('H5 drawdown', _ok(m['c_maxdd']) and m['c_maxdd'] > -MAX_DD and not latched,
         f"sleeve max DD {_p(m['c_maxdd'])}{'; the 25% latch fired' if latched else ''} (needs > -{MAX_DD:.0%})"),
        ('H6 replica', replica['net'] > 0, f"lab simulator net ₹{replica['net']:+,.0f} on {replica['n']} trades"),
    ]
    return all(ok for _, ok, _ in rows), rows


def same_trades(a, b):
    """Share of `a`'s trades that `b` also took (symbol and entry session)."""
    if len(a) == 0:
        return np.nan
    key = lambda t: set(zip(t['symbol'], pd.to_datetime(t['entry_time']).dt.normalize()))   # noqa: E731
    return len(key(a) & key(b)) / len(a)


def years(curves, trades, end):
    out = []
    y = HOLDOUT_FROM.year
    while pd.Timestamp(f'{y}-07-01') <= end:
        a, b = pd.Timestamp(f'{y}-07-01'), pd.Timestamp(f'{y + 1}-07-01')
        row = {'label': f'{y}-{str(y + 1)[2:]}' + (' (to date)' if b > end else '')}
        for k, eq in curves.items():
            e = eq[(eq.index >= a) & (eq.index < b)].dropna()
            prev = eq[eq.index < a].dropna()
            base = prev.iloc[-1] if len(prev) else (e.iloc[0] if len(e) else np.nan)
            row[k] = float(e.iloc[-1] / base - 1) if len(e) and base else np.nan
        x = pd.to_datetime(trades['exit_time']) if len(trades) else pd.Series(dtype='datetime64[ns]')
        sub = trades[(x >= a) & (x < b)] if len(trades) else trades
        row['n'] = len(sub)
        row['net'] = float(sub['net_pnl'].sum()) if len(sub) else 0.0
        out.append(row)
        y += 1
    return out


def run(out_dir, fetch=None, get_list=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or lab.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: current_list(out_dir)))()
    listed = list(dict.fromkeys(listed))
    logger.info(f'fetching {len(listed)} symbols, {FETCH_FROM} to {end}')
    raw = lab.patient(fetch, listed, FETCH_FROM, end)
    index_df = lab.patient(fetch, [INDEX_SYMBOL], FETCH_FROM, end)[INDEX_SYMBOL]
    coverage = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    if coverage < MIN_COVERAGE:
        md = (f'# Swing holdout — VOID\n\nOnly {coverage:.1%} of {len(listed)} listed symbols returned data '
              f'(needs {MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, {})
        return md

    F = build(raw, index_df)
    i, j = window(F)
    n_scored = int((F.elig[i] & np.isfinite(F.mom[i])).sum())
    logger.info(f'panel {len(F.symbols)} symbols x {len(F.dates)} sessions; holdout {F.dates[i].date()} to '
                f'{F.dates[j].date()}; {n_scored} ranked on day one')

    mom15, _ = lab.momentum_book(F, BOOK, i)
    mom10, held = lab.momentum_book(F, MOM_CAPITAL, i)
    exclude = np.zeros(held.shape, dtype=np.int8)
    exclude[:] = held > 0
    exclude[:-1] |= (held[1:] > 0)

    cfg = swing_leader_config()
    frames = frames_from_panel(F.Q, F.P, F.P.symbols)
    logger.info(f'building the live market over {len(frames)} symbols')
    mkt = IndexedMarket(frames, index_df, LeaderPullbackSignalEngine(cfg.leader))
    sess = [d for d in mkt.dates if F.dates[i] <= d <= F.dates[j]]
    locks = lock_fn(held, F.P)

    def live(c, slip, governor=None):
        eq, tr, info = swing_run(mkt, c, SLEEVE, sess, slip, locks=locks, governor=governor)
        return eq, live_trades(tr), info

    logger.info('L1 live, 1.0% risk')
    eq1, tr1, info1 = live(cfg, SLIP_BPS)
    logger.info('L1 live, 15 bps')
    _, tr_s, _ = live(cfg, STRESS_BPS)
    logger.info('L1 live, 1.5% risk')
    hi = dataclasses.replace(cfg, swing_sizing=dataclasses.replace(cfg.swing_sizing, base_risk_pct=RISK_HIGH))
    eq_hi, tr_hi, info_hi = live(hi, SLIP_BPS)
    logger.info('L1 live under the book governor')
    gov, observe, events = governor_for(mom10, GovernorConfig())
    eq_g, tr_g, _ = live(cfg, SLIP_BPS, governor=observe)
    logger.info('L1 lab replica')
    sig, stop, order = lab.signals(F, lab.Spec('LPB'))
    ex = dataclasses.replace(lab.X_HOLD, max_hold=HOLD, name=f'HOLD {HOLD}')
    eq_lab, tr_lab = lab.simulate(F, sig, stop, order, ex, i, j, gate=F.gate, exclude=exclude)

    m1, ms, mhi, mg, mlab = (measure(eq1, tr1), lab.trade_stats(tr_s), measure(eq_hi, tr_hi), measure(eq_g, tr_g),
                             measure(eq_lab, tr_lab))
    passed, gate_rows = decide(m1, ms, mlab, info1['latched'])
    book = _join(mom10, eq1)
    book_hi = _join(mom10, eq_hi)
    res = {'F': F, 'i': i, 'j': j, 'note': note, 'coverage': coverage, 'n_listed': len(listed),
           'n_scored': n_scored, 'passed': passed, 'gate': gate_rows,
           'runs': [('L1 live, 1.0% risk (the test)', m1, True), ('L1 live, 1.5% risk', mhi, True),
                    ('L1 live, under the book governor', mg, True), ('L1 lab replica', mlab, True)],
           'stress': ms, 'info': info1, 'info_hi': info_hi, 'gov': gov.state(), 'events': events,
           'curves': {'L1 1.0%': eq1, 'L1 1.5%': eq_hi, 'momentum ₹1.5L': mom15, 'momentum ₹1L': mom10,
                      'book: mom ₹1L + L1': book, 'book: mom ₹1L + L1 1.5%': book_hi},
           'trades': tr1, 'lab_trades': tr_lab, 'overlap': (same_trades(tr1, tr_lab), same_trades(tr_lab, tr1))}
    md = report(res)
    _save(out_dir, md, res)
    return md


def _join(mom, sleeve):
    s = sleeve.reindex(mom.index).ffill().fillna(SLEEVE) if len(sleeve) else pd.Series(SLEEVE, index=mom.index)
    return mom + s


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def report(r):
    F, i, j = r['F'], r['i'], r['j']
    d0, d1 = F.dates[i].date(), F.dates[j].date()
    md = [f'# Swing holdout — L1 leader pullback, {d0} to {d1}', '',
          f"Data: {r['note']}; {r['coverage']:.1%} of {r['n_listed']} listed symbols returned bars; panel "
          f"{len(F.symbols)} symbols; {r['n_scored']} ranked on the first holdout session. Sentiment neutral "
          f"throughout. Zerodha CNC charges, {SLIP_BPS:.0f} bps slippage a side.", '',
          f"## Verdict: {'PASS — L1 is eligible for capital (the owner decides)' if r['passed'] else 'FAIL — L1 gets no capital'}",
          '', '| rule | result | detail |', '|---|---|---|']
    md += [f'| {name} | {"pass" if ok else "**FAIL**"} | {detail} |' for name, ok, detail in r['gate']]

    md += ['', '## 1 The sleeves', '',
           '| run | trades | win | PF | net / trade | t | avg hold | net ₹ | costs ₹ | CAGR | max DD | Sharpe | Sortino |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for label, m, _ in r['runs']:
        md.append(f"| {label} | {_n(m['n'])} | {_w(m['win'])} | {_f(m['pf'])} | {_pp(m['mean'])} | {_f(m['t'])} | "
                  f"{_f(m['hold'])} | {m['net']:+,.0f} | {m['costs']:,.0f} | {_p(m['c_cagr'])} | {_p(m['c_maxdd'])} | "
                  f"{_f(m['c_sharpe'])} | {_f(m['c_sortino'])} |")
    s = r['stress']
    md += ['', f"At {STRESS_BPS:.0f} bps a side: {_n(s['n'])} trades, {_pp(s['mean'])} a trade, net ₹{s['net']:+,.0f}.",
           f"Live and lab took the same trade (symbol and entry day) in {_w(r['overlap'][0])} of live trades and "
           f"{_w(r['overlap'][1])} of lab trades; the engine adds a heat cap, a sector cap, the loss-streak "
           f"half-size breaker and sells a time exit at the 30th close rather than the next open."]
    info = r['info']
    if info.get('declined'):
        top = sorted(info['declined'].items(), key=lambda kv: -kv[1])[:6]
        md.append('Most common reasons the live engine passed on a signal: '
                  + '; '.join(f'{k} ({v})' for k, v in top) + '.')

    t = r['trades']
    if len(t):
        g = t.groupby(t['exit_reason'].astype(str).str.replace(r'\s*\(.*', '', regex=True))
        md += ['', '| exit | trades | win | net ₹ | net / trade |', '|---|---|---|---|---|']
        for why, x in sorted(g, key=lambda kv: -len(kv[1])):
            md.append(f"| {why} | {len(x)} | {_w((x['net_pnl'] > 0).mean())} | {x['net_pnl'].sum():+,.0f} | "
                      f"{_pp(x['net_ret'].mean())} |")

    md += ['', '## 2 The short-run question', '',
           'Pre-registered: L1 beats momentum in the short run if its median rolling 63-session return AND '
           'its 10th percentile are both above momentum B4 on ₹1,50,000.', '',
           '| curve | CAGR | max DD | Sharpe | 21d median | 21d p10 | 63d median | 63d p10 | 63d % up | 126d median | 126d p10 |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    rows = {}
    for k, eq in r['curves'].items():
        eq = eq.dropna()
        c, a, b, d = curve_stats(eq), lab.rolling(eq, 21), lab.rolling(eq, 63), lab.rolling(eq, 126)
        rows[k] = b
        md.append(f"| {k} | {_p(c['cagr'])} | {_p(c['maxdd'])} | {_f(c['sharpe'])} | {_p(a['med'])} | {_p(a['p10'])} | "
                  f"{_p(b['med'])} | {_p(b['p10'])} | {_w(b['pos'])} | {_p(d['med'])} | {_p(d['p10'])} |")
    a, b = rows['L1 1.0%'], rows['momentum ₹1.5L']
    beats = _ok(a['med']) and _ok(b['med']) and a['med'] > b['med'] and a['p10'] > b['p10']
    md += ['', f"**Answer: L1 {'beats' if beats else 'does not beat'} momentum in the short run** (63-session median "
           f"{_p(a['med'])} vs {_p(b['med'])}; 10th percentile {_p(a['p10'])} vs {_p(b['p10'])})."]

    yr = years({'L1': r['curves']['L1 1.0%'], 'mom': r['curves']['momentum ₹1.5L'],
                'book': r['curves']['book: mom ₹1L + L1']}, r['trades'], F.dates[j])
    md += ['', '## 3 Year by year (Jul-Jun)', '',
           '| year | L1 sleeve | momentum ₹1.5L | book | L1 trades closed | L1 net ₹ |', '|---|---|---|---|---|---|']
    for y in yr:
        flag = ' ⚠ too few to judge' if y['n'] < MIN_JUDGE else ''
        md.append(f"| {y['label']} | {_p(y['L1'])} | {_p(y['mom'])} | {_p(y['book'])} | {y['n']}{flag} | "
                  f"{y['net']:+,.0f} |")

    st, ev = r['gov'], r['events']
    md += ['', '## 4 Under the book governor', '',
           f"Book = momentum on ₹1,00,000 + L1 on ₹50,000, floor ₹1,40,000, hard floor ₹1,32,000, a kill halts "
           f"swing only. Entered recovery {sum(1 for _, e, _ in ev if e == 'entered recovery')} times, recovered "
           f"{sum(1 for _, e, _ in ev if e == 'recovered')} times; "
           + (f"killed on {st['killed_on']} ({st['kill_reason']}), after which L1 opened nothing."
              if st.get('killed_on') else 'never killed.')]
    if ev:
        md += [''] + [f'- {d}: {e} (book ₹{q:,.0f})' for d, e, q in ev[:12]]
        if len(ev) > 12:
            md.append(f'- … {len(ev) - 12} more')
    return '\n'.join(md)


def _ok(x):
    return x is not None and np.isfinite(x)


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


def _save(out_dir, md, res):
    with open(os.path.join(out_dir, 'SWING_HOLDOUT.md'), 'w') as fh:
        fh.write(md + '\n')
    try:
        if res.get('trades') is not None:
            res['trades'].to_csv(os.path.join(out_dir, 'swing_holdout_trades.csv'), index=False)
        if res.get('curves'):
            pd.DataFrame(res['curves']).to_csv(os.path.join(out_dir, 'swing_holdout_curves.csv'))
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
