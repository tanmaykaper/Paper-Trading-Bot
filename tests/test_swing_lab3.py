"""Swing lab round 3: the traders' exits (a partial sale, a breakeven stop,
an average trail), causal setups, and the discovery / confirmation seal."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nsebot.costs import DEFAULT_CHARGES
from nsebot.research import swing_lab as L1
from nsebot.research import swing_lab3 as L3
from test_swing_holdout import _fetch
from test_swing_lab import _synthetic, fake, one_signal

SLIP = 5e-4
PX = 100.0 * (1 + SLIP)


def lab3(T, N):
    F = fake(T, N)
    low = np.full((T, N), 50.0)
    return SimpleNamespace(F=F, ema={10: low.copy(), 20: low.copy()}, sma={5: np.full((T, N), 1e9)})


def rise_from(X, t0, px=104.0):
    for a in (X.F.o, X.F.h, X.F.l, X.F.c):
        a[t0:] = px


def test_up_on_day_three_sells_half_then_the_rest_on_the_average():
    X = lab3(12, 1)
    rise_from(X, 4)
    X.F.o[5], X.F.h[5] = 105.0, 105.0
    X.F.o[8], X.F.h[8] = 106.0, 106.0
    X.ema[10][7] = 200.0                                  # day 6 of the trade closes under EMA-10
    sig, stop, order = one_signal(12, 1)
    eq, tr = L3.simulate(X, sig, stop, order, L3.XP10, 0, 11)
    assert len(tr) == 1
    r = tr.iloc[0]
    q = int(0.01 * 50_000 / (PX - 95.0))
    v1, v2 = (q // 2) * 105.0 * (1 - SLIP), (q - q // 2) * 106.0 * (1 - SLIP)
    fees = (DEFAULT_CHARGES.cnc(q * PX, 0.0, dp_charged=False) + DEFAULT_CHARGES.cnc(0.0, v1)
            + DEFAULT_CHARGES.cnc(0.0, v2))                # each sale pays its own DP charge
    assert r['exit_reason'] == 'close < EMA-10' and bool(r['partial'])
    assert r['entry_time'] == X.F.dates[2] and r['exit_time'] == X.F.dates[8] and r['bars_held'] == 6
    assert r['net_pnl'] == pytest.approx(v1 + v2 - q * PX - fees)
    assert r['costs'] == pytest.approx(fees)
    assert r['net_r'] == pytest.approx(r['net_pnl'] / (q * (PX - 95.0)))
    assert eq.iloc[-1] == pytest.approx(50_000 + r['net_pnl'])


def test_down_on_day_three_keeps_the_full_size_and_the_first_stop():
    X = lab3(12, 1)
    X.F.c[4] = 99.0
    X.F.o[6], X.F.h[6], X.F.l[6], X.F.c[6] = 99.0, 99.0, 94.0, 94.5
    sig, stop, order = one_signal(12, 1)
    _, tr = L3.simulate(X, sig, stop, order, L3.XP10, 0, 11)
    r = tr.iloc[0]
    q = int(0.01 * 50_000 / (PX - 95.0))
    assert r['exit_reason'] == 'stop' and not bool(r['partial']) and r['bars_held'] == 5
    assert r['buy_value'] == pytest.approx(q * PX)
    sell = q * 95.0 * (1 - SLIP)
    assert r['net_pnl'] == pytest.approx(sell - q * PX - DEFAULT_CHARGES.cnc(q * PX, 0.0, dp_charged=False)
                                         - DEFAULT_CHARGES.cnc(0.0, sell))


def test_after_the_partial_sale_the_stop_sits_at_breakeven():
    X = lab3(12, 1)
    rise_from(X, 4)
    X.F.o[5], X.F.h[5] = 105.0, 105.0
    X.F.l[6] = 100.0                                      # under entry + 0.3%
    sig, stop, order = one_signal(12, 1)
    _, tr = L3.simulate(X, sig, stop, order, L3.XP20, 0, 11)
    r = tr.iloc[0]
    assert r['exit_reason'] == 'breakeven stop' and bool(r['partial'])
    q = int(0.01 * 50_000 / (PX - 95.0))
    v1, v2 = (q // 2) * 105.0 * (1 - SLIP), (q - q // 2) * PX * 1.003 * (1 - SLIP)
    assert r['net_pnl'] == pytest.approx(v1 + v2 - q * PX - r['costs'])


def test_no_partial_on_a_hold_exit_and_the_time_limit_holds():
    X = lab3(40, 1)
    rise_from(X, 4)
    sig, stop, order = one_signal(40, 1)
    _, tr = L3.simulate(X, sig, stop, order, L3.HOLD30, 0, 39)
    r = tr.iloc[0]
    assert r['exit_reason'] == 'time' and not bool(r['partial']) and r['bars_held'] == 30


def test_the_rsi2_exit_sells_after_a_close_over_the_five_day_average():
    X = lab3(12, 1)
    X.sma[5][5] = 90.0
    sig, stop, order = one_signal(12, 1)
    _, tr = L3.simulate(X, sig, stop, order, L3.XR, 0, 11)
    r = tr.iloc[0]
    assert r['exit_reason'] == 'close > SMA-5' and r['exit_time'] == X.F.dates[6]


def test_a_tight_stop_that_costs_more_than_015r_is_not_taken():
    X = lab3(12, 1)
    sig, stop, order = one_signal(12, 1, stop=99.5)       # 0.55 rupees of risk a share
    _, tr = L3.simulate(X, sig, stop, order, L3.XP10, 0, 11)
    assert len(tr) == 0


def test_indicators():
    up = pd.DataFrame({'a': np.linspace(100, 130, 60)})
    down = pd.DataFrame({'a': np.linspace(130, 100, 60)})
    assert L3._rsi(up, 2).iloc[-1, 0] == pytest.approx(100.0)
    assert L3._rsi(down, 2).iloc[-1, 0] == pytest.approx(0.0, abs=1e-9)
    adx = L3._adx(up + 1, up - 1, up)
    assert adx.iloc[-1, 0] > 50


def test_the_grid_is_the_one_registered():
    g = L3.grid()
    assert len(g) == 32 and len({L3.label(*x) for x in g}) == 32
    fams = pd.Series([s.family for s, _, _ in g]).value_counts().to_dict()
    assert fams == {'QBO': 6, 'EP': 6, 'VCP': 6, 'HG': 6, 'MB': 4, 'RSI2': 2, 'LPB': 2}
    names = [n for n, _, _ in L3.neighbours(L3.Setup('QBO'), L3.XP10)]
    assert names[-2:] == ['partial at day 2', 'partial at day 5'] and len(names) == 10
    hold = [ex.max_hold for _, _, ex in L3.neighbours(L3.Setup('EP'), L3.HOLD30)][-2:]
    assert hold == [25, 35]


def _with_events(raw, seed=3):
    """Synthetic bars plus some gaps and bursts, so every setup has a chance to fire."""
    rng = np.random.default_rng(seed)
    out = {}
    for s, d in raw.items():
        d = d.copy()
        for t in rng.choice(np.arange(300, len(d) - 5), 6, replace=False):
            k = 1.10 if rng.random() < 0.5 else 1.05
            for col in ('open', 'high', 'low', 'close'):
                d.loc[t:, col] *= k
            d.loc[t, 'low'] = d.loc[t, 'open'] * 0.995
            d.loc[t, 'high'] = d.loc[t, 'close'] * 1.005
            d.loc[t, 'volume'] *= 5
        out[s] = d
    return out


def test_every_setup_is_decided_from_past_bars_only(monkeypatch):
    names = [f'X{i}' for i in range(30)]
    raw = _with_events(_synthetic(names + ['^NSEI'], '2016-07-01', '2022-06-30'))
    index_df = raw.pop('^NSEI')
    cut = pd.Timestamp('2020-06-30')
    short = {s: d[d['datetime'] <= cut].reset_index(drop=True) for s, d in raw.items()}
    full = L3.Lab3(L1.build(raw, index_df))
    part = L3.Lab3(L1.build(short, index_df[index_df['datetime'] <= cut]))
    assert list(full.F.symbols) == list(part.F.symbols)
    n = len(part.F.dates)
    fired = 0
    for s, ex, f in L3.grid():
        a, b = L3.signals(full, s), L3.signals(part, s)
        assert np.array_equal(a[0][:n], b[0]), s.family
        same = a[0][:n]
        assert np.allclose(a[1][:n][same], b[1][same]), s.family
        g1, g2 = full.gate(f), part.gate(f)
        if g1 is not None:
            assert np.array_equal(g1[:n], g2)
        fired += int(same.sum() > 0)
    assert fired >= 20


def test_selection_sees_only_discovery_and_confirmation_only_the_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(L3, 'rules', lambda m: [])        # force a pick, to exercise the confirmation
    monkeypatch.setattr(L3, 'PLATEAU', 0.0)
    seen = []
    real = L1.build

    def spy(raw, index_df):
        F = real(raw, index_df)
        seen.append(F.dates[-1])
        return F
    monkeypatch.setattr(L1, 'build', spy)
    names = [f'X{i}' for i in range(40)]
    md = L3.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'))
    assert seen and all(d <= L1.DISCOVERY_END for d in seen)
    assert '## D · Confirmation' in md and 'momentum' in md and '| year (Jul-Jun)' in md
    tr = pd.read_csv(tmp_path / 'swing_lab3_confirm_trades.csv')
    assert len(tr) > 0 and (pd.to_datetime(tr['entry_time']) >= L3.HOLDOUT_FROM).all()
    assert (tmp_path / 'SWING_LAB3.md').exists()


def test_a_data_failure_is_void(tmp_path, monkeypatch):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(L1._time, 'sleep', lambda s: None)
    names = [f'X{i}' for i in range(40)]
    thin = lambda symbols, start, end: {k: v for k, v in _fetch(symbols, start, end).items()   # noqa: E731
                                        if k == '^NSEI' or int(k[1:]) < 20}
    md = L3.run(str(tmp_path), fetch=thin, get_list=lambda: (names, 'synthetic'))
    assert 'VOID' in md and '₹' not in md
    assert not (tmp_path / 'swing_lab3_confirm_trades.csv').exists()
