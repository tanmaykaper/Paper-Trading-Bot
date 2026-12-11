"""The swing lab: its simulator's fills and exits, and its discovery seal."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nsebot.costs import DEFAULT_CHARGES
from nsebot.research import swing_lab as lab


def fake(T, N, px=100.0, atr=1.0):
    a = np.full((T, N), px)
    return SimpleNamespace(o=a.copy(), h=a.copy(), l=a.copy(), c=a.copy(), atr=np.full((T, N), atr), e5=a.copy(),
                           buy_ok=np.ones((T, N), dtype=bool), sell_ok=np.ones((T, N), dtype=bool),
                           dates=pd.bdate_range('2020-01-01', periods=T), symbols=[f'S{j}' for j in range(N)])


def one_signal(T, N, t=1, j=0, stop=95.0):
    sig = np.zeros((T, N), dtype=bool)
    sig[t, j] = True
    return sig, np.full((T, N), stop), np.zeros((T, N))


def test_a_stop_fills_at_the_stop_with_charges():
    F = fake(8, 1)
    F.o[3, 0], F.h[3, 0], F.l[3, 0], F.c[3, 0] = 99.0, 99.0, 94.0, 95.5
    sig, stop, order = one_signal(8, 1)
    _, tr = lab.simulate(F, sig, stop, order, lab.X_HOLD, 0, 7)
    assert len(tr) == 1
    r = tr.iloc[0]
    px = 100.0 * (1 + 5e-4)
    q = int(0.01 * 50_000 / (px - 95.0))
    assert r['exit_reason'] == 'stop' and r['bars_held'] == 2
    sell = q * 95.0 * (1 - 5e-4)
    fees = DEFAULT_CHARGES.cnc(q * px, 0.0, dp_charged=False) + DEFAULT_CHARGES.cnc(0.0, sell)
    assert r['net_pnl'] == pytest.approx(sell - q * px - fees)
    assert r['costs'] == pytest.approx(fees)


def test_a_gap_through_the_stop_fills_at_the_open():
    F = fake(8, 1)
    F.o[3, 0], F.h[3, 0], F.l[3, 0], F.c[3, 0] = 90.0, 92.0, 89.0, 91.0
    sig, stop, order = one_signal(8, 1)
    _, tr = lab.simulate(F, sig, stop, order, lab.X_HOLD, 0, 7)
    q = int(0.01 * 50_000 / (100.05 - 95.0))
    assert tr.iloc[0]['net_pnl'] < q * (90.0 * 0.9995 - 100.05) + 1e-6


def test_the_time_exit_holds_ten_sessions_and_sells_at_the_next_open():
    F = fake(15, 1)
    sig, stop, order = one_signal(15, 1)
    eq, tr = lab.simulate(F, sig, stop, order, lab.X_HOLD, 0, 14)
    r = tr.iloc[0]
    assert r['exit_reason'] == 'time' and r['bars_held'] == 10
    assert r['exit_time'] == F.dates[12] and r['entry_time'] == F.dates[2]
    assert eq.iloc[-1] == pytest.approx(50_000 + r['net_pnl'])


def test_breakeven_after_one_r_then_a_stop_near_the_entry():
    F = fake(8, 1, atr=10.0)
    F.h[3, 0] = 106.0                                   # +1R (R = 5.05) touched on day 3
    F.o[4, 0], F.h[4, 0], F.l[4, 0], F.c[4, 0] = 103.0, 103.0, 100.0, 101.0
    sig, stop, order = one_signal(8, 1)
    _, tr = lab.simulate(F, sig, stop, order, lab.X_TRAIL, 0, 7)
    r = tr.iloc[0]
    assert r['exit_reason'] == 'stop'
    q = int(0.01 * 50_000 / 5.05)
    assert r['net_pnl'] == pytest.approx(q * (100.05 * 1.003 * 0.9995 - 100.05) - r['costs'])


def test_no_buy_in_a_name_momentum_holds_or_while_the_gate_is_shut():
    T, N = 15, 2
    F = fake(T, N)
    sig = np.zeros((T, N), dtype=bool)
    sig[1] = True
    stop, order = np.full((T, N), 95.0), np.zeros((T, N))
    ex = np.zeros((T, N), dtype=np.int8)
    ex[1, 0] = 1
    _, tr = lab.simulate(F, sig, stop, order, lab.X_HOLD, 0, T - 1, exclude=ex)
    assert list(tr['symbol']) == ['S1']
    gate = np.ones(T, dtype=bool)
    gate[1] = False
    _, tr = lab.simulate(F, sig, stop, order, lab.X_HOLD, 0, T - 1, gate=gate)
    assert len(tr) == 0


def test_five_slots_filled_best_first():
    T, N = 15, 7
    F = fake(T, N)
    sig = np.zeros((T, N), dtype=bool)
    sig[1] = True
    order = np.tile(np.arange(N, dtype=float), (T, 1))
    _, tr = lab.simulate(F, sig, np.full((T, N), 95.0), order, lab.X_HOLD, 0, T - 1)
    assert sorted(tr['symbol']) == ['S2', 'S3', 'S4', 'S5', 'S6']


def test_forward_returns_run_from_the_next_open():
    F = fake(12, 2)
    F.c = np.arange(1, 25, dtype=float).reshape(12, 2) + 100
    F.o = F.c - 0.5
    F.elig = np.ones((12, 2), dtype=bool)
    fw = lab.forward(F)
    fwd, mkt = fw[5]
    assert fwd[2, 1] == pytest.approx(F.c[7, 1] / F.o[3, 1] - 1)
    assert np.isnan(fwd[7, 0]) and np.isfinite(fwd[6, 0])
    assert mkt[2] == pytest.approx(fwd[2].mean())


def _synthetic(symbols, start, end, seed=7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    out = {}
    for k, s in enumerate(symbols):
        r = rng.normal(0.0004 * (k % 5), 0.02, len(days))
        c = 150 * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.004, len(days)))
        u = np.abs(rng.normal(0, 0.01, len(days)))
        v = 1e6 * np.where(rng.random(len(days)) < 0.06, 3.0, 1.0)
        out[s] = pd.DataFrame({'datetime': days, 'open': o, 'high': np.maximum(o, c) * (1 + u),
                               'low': np.minimum(o, c) * (1 - u), 'close': c, 'volume': v})
    return out


def test_the_lab_never_sees_a_bar_after_the_discovery_end(tmp_path, monkeypatch):
    from nsebot.universe import INDEX_SYMBOL
    monkeypatch.setattr(lab, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(30)]
    asked = []

    def fetch(symbols, start, end):
        asked.append(end)
        data = _synthetic(list(symbols), '2016-07-01', '2023-03-31')   # a careless source returns too much
        return data

    seen = {}
    real_build = lab.build

    def spy(raw, index_df):
        F = real_build(raw, index_df)
        seen['F'] = F
        return F
    monkeypatch.setattr(lab, 'build', spy)
    md = lab.run(str(tmp_path), fetch=fetch, get_list=lambda: (names, 'synthetic'), primary=['X0'])
    assert all(pd.Timestamp(e) <= lab.DISCOVERY_END + pd.Timedelta(days=1) for e in asked)
    F = seen['F']
    assert F.dates[-1] <= lab.DISCOVERY_END
    assert len(F.dates) > 1000 and F.start < F.end
    assert '## C · Selection' in md and (tmp_path / 'SWING_LAB.md').exists()
    assert INDEX_SYMBOL not in F.symbols


def test_a_rate_limited_symbol_is_fetched_again(monkeypatch):
    calls = []

    def flaky(symbols, start, end):
        calls.append(list(symbols))
        return {s: f'bars {s}' for s in symbols if s != 'B' or len(calls) > 1}
    got = lab.patient(flaky, ['A', 'B', 'C'], '2016-07-01', '2022-07-01', passes=3, wait_s=0)
    assert got == {'A': 'bars A', 'B': 'bars B', 'C': 'bars C'}
    assert calls == [['A', 'B', 'C'], ['B']]


def test_a_symbol_with_no_bars_in_the_window_costs_only_the_retries():
    calls = []

    def never(symbols, start, end):
        calls.append(list(symbols))
        return {s: 1 for s in symbols if s != 'NEWIPO'}
    got = lab.patient(never, ['A', 'NEWIPO'], '2016-07-01', '2022-07-01', passes=2, wait_s=0)
    assert set(got) == {'A'} and calls == [['A', 'NEWIPO'], ['NEWIPO'], ['NEWIPO']]


def test_the_symbol_list_stops_at_the_discovery_end():
    text = ('SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE\n'
            'OLDCO,Old Co,EQ,06-OCT-2008,10\n'
            'EDGE,Edge Co,BE,30-JUN-2022,10\n'
            'NEWCO,New Co,EQ,01-JUL-2022,10\n'
            'NODATE,No Date Co,EQ,,10\n'
            'BOND,Some Bond,N1,06-OCT-2008,10\n')
    assert lab.listed_by(text, lab.DISCOVERY_END) == ['EDGE', 'NODATE', 'OLDCO']
    assert lab.listed_by('<html>blocked</html>', lab.DISCOVERY_END) is None


def test_round_two_neighbours_step_the_hold_both_ways():
    from nsebot.research import swing_lab2 as lab2
    ex = next(x for x in lab2.exits() if x.name == 'HOLD 20')
    labels = [label for label, _, _ in lab2.neighbours(lab.Spec('LPB'), ex)]
    assert labels == ['leaders top 5%', 'leaders top 20%', 'stop 2 x ATR', 'stop 3 x ATR', 'time exit 15',
                      'time exit 25']
    assert len(lab2.exits()) == 8 and {x.max_hold for x in lab2.exits()} == {10, 15, 20, 30}


def test_round_two_runs_sealed_on_synthetic_data(tmp_path, monkeypatch):
    from nsebot.research import swing_lab2 as lab2
    monkeypatch.setattr(lab, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(30)]
    md = lab2.run(str(tmp_path), fetch=lambda s, a, b: _synthetic(list(s), '2016-07-01', '2023-03-31'),
                  get_list=lambda: (names, 'synthetic'), primary=['X0'])
    assert '## 4 · The short-run question' in md and '→ 2022-06-30' in md
