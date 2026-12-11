"""The swing walk-forward study (nsebot/research/swing_wf.py) on fake data:
its shortcuts must not change any result, and the gate must say what it says."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nsebot.engine import DailyMarket
from nsebot.research import swing_wf as wf
from nsebot.research.diagnosis import rotate
from nsebot.research.experiments import Panel
from nsebot.signals import PullbackSignalEngine
from conftest import daily_frame


def market_data(n_sym=24, start='2017-04-03', end='2019-03-29', seed=11):
    """Trending names with an occasional sharp 3-session fall and a
    high-volume reversal bar — enough for S5 and B4 to trade."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    out = {}
    for k in range(n_sym):
        r = rng.normal(0.0012 + 0.0004 * (k % 5), 0.013, T)
        vol = np.full(T, 600_000.0)
        for t0 in range(230 + 7 * k, T - 15, 45):
            r[t0:t0 + 3] = -0.035
            r[t0 + 3] = 0.045
            vol[t0 + 3] = 1_500_000.0
        close = rng.uniform(150, 400) * np.exp(np.cumsum(r))
        df = daily_frame(close, vol, start=start)
        df['open'] = df['close'].shift(1).fillna(df['close'])
        df['high'] = df[['open', 'close']].max(axis=1) * 1.004
        df['low'] = df[['open', 'close']].min(axis=1) * 0.996
        out[f'S{k:02d}'] = df
    out['^NSEI'] = daily_frame(20000 * np.exp(np.cumsum(np.full(T, 0.0005))), start=start)
    return out


DATA = market_data()


def fake_fetch(symbols, start, end):
    return {s: DATA[s].copy() for s in symbols if s in DATA}


def fake_list():
    return [s for s in DATA if not s.startswith('^')], 'fake list'


def test_the_indexed_market_returns_exactly_the_plain_markets_signals():
    u = {s: d for s, d in DATA.items() if not s.startswith('^')}
    plain = DailyMarket(u, DATA['^NSEI'], PullbackSignalEngine())
    fast = wf.IndexedMarket(u, DATA['^NSEI'], PullbackSignalEngine())
    hits = 0
    for d in plain.dates[200:]:
        a, b = plain.signals(d), fast.signals(d)
        assert [(s.symbol, s.stop, s.score) for s in a] == [(s.symbol, s.stop, s.score) for s in b]
        hits += len(a)
    assert hits > 10


def test_momentum_round_trips_are_rebuilt_from_the_held_log():
    dates = pd.bdate_range('2024-01-01', periods=8)
    Q = SimpleNamespace(a={'open': np.array([[100.0], [101], [102], [103], [104], [105], [106], [107]])})
    held = np.array([[0], [0], [10], [10], [10], [0], [0], [5]])
    t = wf.momentum_trades(Q, held, dates, 0, 7, slip_bps=0.0)
    assert len(t) == 1                                   # the last run is still open at the window's end
    row = t.iloc[0]
    assert row['entry_time'] == dates[2] and row['exit_time'] == dates[5] and row['bars_held'] == 3
    assert row['net_pnl'] == pytest.approx(10 * (105 - 102) - row['costs'])


def test_slippage_in_the_rotation_costs_money_and_zero_changes_nothing():
    u = {s: d for s, d in DATA.items() if not s.startswith('^')}
    P = Panel(u)
    c = P.df['close']
    score = (c.shift(21) / c.shift(120) - 1).to_numpy()
    base, _, _ = rotate(P, score, P.liquid, n=5)
    zero, _, _ = rotate(P, score, P.liquid, n=5, slippage_bps=0.0)
    slip, _, _ = rotate(P, score, P.liquid, n=5, slippage_bps=15.0)
    pd.testing.assert_series_equal(base, zero)
    assert slip.iloc[-1] < base.iloc[-1]


def _measured(**over):
    good = {'n': 150, 'mean_r': 0.2, 't': 2.5, 'net': 5_000.0}
    m = {'full': dict(good), 'early': {**good, 'n': 60}, 'late': {**good, 'n': 90}, 'u2': dict(good),
         'stress': dict(good), 'sleeve': {'cagr': 0.10, 'maxdd': -0.12},
         'a0': {'maxdd': -0.50, 'sharpe': 1.0}, 'a1': {'maxdd': -0.40, 'sharpe': 0.95},
         'folds': [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0]}
    m.update(over)
    return m


def test_the_gate_passes_only_when_every_rule_holds():
    ok, rows = wf.decide(_measured())
    assert ok and all(r[1] for r in rows) and len(rows) == 7
    fails = {
        'G1 trades': {'late': {'n': 29, 'mean_r': 0.2, 't': 2.5, 'net': 1.0}},
        'G2 edge': {'full': {'n': 150, 'mean_r': 0.2, 't': 1.9, 'net': 1.0}},
        'G3 stability': {'folds': [1.0] * 4 + [-1.0] * 4},
        'G4 hurdle': {'sleeve': {'cagr': 0.06, 'maxdd': -0.1}},
        'G5 drawdown': {'sleeve': {'cagr': 0.2, 'maxdd': -0.21}},
        'G6 costs': {'stress': {'n': 150, 'mean_r': -0.01, 't': -0.1, 'net': -1.0}},
        'G7 book': {'a1': {'maxdd': -0.55, 'sharpe': 1.2}},
    }
    for rule, over in fails.items():
        ok, rows = wf.decide(_measured(**over))
        assert not ok and [r[0] for r in rows if not r[1]] == [rule]
    ok, rows = wf.decide(_measured(u2={'n': 150, 'mean_r': float('nan'), 't': np.nan, 'net': 0.0}))
    assert not ok                                          # no data is not a pass


def test_curve_and_trade_measures():
    eq = pd.Series([100.0, 110.0, 99.0, 120.0], index=pd.bdate_range('2024-01-01', periods=4))
    c = wf.curve_stats(eq)
    assert c['ret'] == pytest.approx(0.2) and c['maxdd'] == pytest.approx(-0.1)
    t = wf.trade_stats(pd.DataFrame({'net_pnl': [100.0, -50.0, 30.0], 'net_r': [1.0, -0.5, 0.3],
                                     'bars_held': [3, 5, 4], 'costs': [10.0, 10.0, 10.0]}))
    assert t['n'] == 3 and t['pf'] == pytest.approx(130 / 50) and t['hold'] == 4 and t['costs'] == 30
    assert wf.trade_stats(None)['n'] == 0


def test_the_study_runs_end_to_end_on_fake_data(tmp_path):
    md = wf.run(str(tmp_path), fetch=fake_fetch, get_list=fake_list, primary=['S00', 'S01', 'S02', 'S03', 'S04',
                                                                              'S05', 'S06', 'S07'])
    for needle in ('## 1 · The three books', 'A0 baseline', 'A2 A1 + sentiment (neutral) + governor',
                   '## 4 · Walk-forward folds', '## 5 · Promotion gate', 'Verdict:', 'Sentiment is neutral'):
        assert needle in md
    assert 'Verdict: PASS' not in md                       # a year of fake data cannot clear 100 trades
    assert (tmp_path / 'SWING_WF.md').exists() and (tmp_path / 'swing_wf_books.csv').exists()
    books = pd.read_csv(tmp_path / 'swing_wf_books.csv', index_col=0)
    assert books.iloc[0]['A0'] == pytest.approx(wf.CAPITAL, rel=1e-6)
    assert books.iloc[0]['A1'] == pytest.approx(wf.CAPITAL, rel=1e-6)


def test_a_study_with_most_symbols_missing_is_not_judged(tmp_path):
    def thin_list():
        syms, _ = fake_list()
        return syms + [f'GHOST{i}' for i in range(80)], 'fake list with ghosts'
    md = wf.run(str(tmp_path), fetch=fake_fetch, get_list=thin_list, primary=['S00', 'S01'])
    assert 'NOT JUDGED' in md
