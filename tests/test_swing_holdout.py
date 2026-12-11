"""The swing holdout study: it trades only inside the holdout, judges the
live engine, and a data failure prints no result."""

import dataclasses

import numpy as np
import pandas as pd

from nsebot.config import LeaderSignalConfig, swing_leader_config
from nsebot.research import swing_holdout as ho
from test_swing_lab import _synthetic


def _fetch(symbols, start, end):
    from nsebot.universe import INDEX_SYMBOL
    data = _synthetic([s for s in symbols if s != INDEX_SYMBOL], start, '2023-09-29', seed=4)
    if INDEX_SYMBOL in symbols:
        days = pd.bdate_range(start, '2023-09-29')
        data[INDEX_SYMBOL] = pd.DataFrame({'datetime': days, 'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': 1.0,
                                           'volume': 1.0})
    return data


def test_the_holdout_runs_end_to_end_and_trades_only_inside_its_window(tmp_path, monkeypatch):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    small = dataclasses.replace(swing_leader_config(), leader=LeaderSignalConfig(min_scored=10))
    monkeypatch.setattr(ho, 'swing_leader_config', lambda: small)
    names = [f'X{i}' for i in range(40)]
    md = ho.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'))
    assert '## Verdict:' in md and 'H6 replica' in md and 'Answer: L1' in md
    trades = pd.read_csv(tmp_path / 'swing_holdout_trades.csv')
    assert len(trades) > 0
    assert (pd.to_datetime(trades['entry_time']) >= ho.HOLDOUT_FROM).all()
    curves = pd.read_csv(tmp_path / 'swing_holdout_curves.csv', index_col=0, parse_dates=True)
    assert curves.index.min() >= ho.HOLDOUT_FROM


def test_a_data_failure_is_void_and_shows_no_result(tmp_path, monkeypatch):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(ho.lab._time, 'sleep', lambda s: None)          # the re-fetch passes' pauses
    names = [f'X{i}' for i in range(40)]
    thin = lambda symbols, start, end: {k: v for k, v in _fetch(symbols, start, end).items()   # noqa: E731
                                        if k == '^NSEI' or int(k[1:]) < 20}
    md = ho.run(str(tmp_path), fetch=thin, get_list=lambda: (names, 'synthetic'))
    assert 'VOID' in md and 'Verdict' not in md and '₹' not in md
    assert not (tmp_path / 'swing_holdout_trades.csv').exists()


def test_the_gate_needs_all_six_rules():
    m = {'n': 150, 'n1': 70, 'n2': 80, 'mean': 0.02, 't': 2.5, 'd1': 1.0, 'd2': 1.0, 'c_maxdd': -0.15}
    ok, rows = ho.decide(m, {'mean': 0.01}, {'net': 10.0, 'n': 140}, latched=False)
    assert ok and len(rows) == 6
    for bad in ({'t': 1.9}, {'n2': 29}, {'d1': -1.0}, {'c_maxdd': -0.26}):
        assert not ho.decide(dict(m, **bad), {'mean': 0.01}, {'net': 10.0, 'n': 140}, latched=False)[0]
    assert not ho.decide(m, {'mean': -0.001}, {'net': 10.0, 'n': 140}, latched=False)[0]
    assert not ho.decide(m, {'mean': 0.01}, {'net': -1.0, 'n': 140}, latched=False)[0]
    assert not ho.decide(m, {'mean': 0.01}, {'net': 10.0, 'n': 140}, latched=True)[0]


def test_live_trades_are_put_in_the_lab_columns():
    t = pd.DataFrame({'qty': [10], 'entry_price': [100.0], 'entry_time': ['2023-01-02'], 'exit_time': ['2023-02-10'],
                      'symbol': ['A'], 'net_pnl': [50.0], 'costs': [5.0], 'bars_held': [28], 'net_r': [0.4],
                      'exit_reason': ['max hold 30 bars']})
    out = ho.live_trades(t)
    assert list(out.columns) == ho.TRADE_COLS
    assert out['net_ret'].iloc[0] == 0.05 and out['buy_value'].iloc[0] == 1000.0
    assert np.isnan(ho.same_trades(out.iloc[:0], out)) and ho.same_trades(out, out) == 1.0
