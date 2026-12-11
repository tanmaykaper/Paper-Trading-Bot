"""Swing lab round 4: the rank rotation with a stop on every position."""

import numpy as np
import pandas as pd
import pytest

from nsebot.costs import DEFAULT_CHARGES
from nsebot.research import swing_lab as L1
from nsebot.research import swing_lab4 as L4
from test_swing_holdout import _fetch
from test_swing_lab import fake

SLIP = 5e-4


def panel(T, N, atr=2.0):
    F = fake(T, N, atr=atr)
    F.elig = np.ones((T, N), dtype=bool)
    return F


def test_buys_the_best_ranked_sized_to_one_and_a_half_percent_risk():
    F = panel(10, 3)
    score = np.tile([3.0, 2.0, 1.0], (10, 1))
    r = L4.Rot('R63', k=2.5, n=1, band=2, every=5)
    _, tr = L4.simulate(F, score, r, 0, 9)
    assert len(tr) == 0                                    # still held at the end
    eq, _ = L4.simulate(F, score, r, 0, 9)
    px, stop = 100 * (1 + SLIP), 100 - 2.5 * 2.0
    q = int(min(0.015 * 50_000 / (px - stop), 0.20 * 50_000 / px))
    fee = DEFAULT_CHARGES.cnc(q * px, 0.0, dp_charged=False)
    assert eq.iloc[1] == pytest.approx(50_000 - q * px - fee + q * 100.0)


def test_a_holding_that_leaves_the_band_is_sold_at_the_next_open():
    F = panel(14, 3)
    score = np.tile([3.0, 2.0, 1.0], (14, 1))
    score[5:, 0] = 0.0                                     # rank 3 of 3 at the second rebalance
    r = L4.Rot('R63', n=1, band=2, every=5)
    _, tr = L4.simulate(F, score, r, 0, 13)
    first = tr.iloc[0]
    assert first['symbol'] == 'S0' and first['exit_reason'] == 'rank'
    assert first['entry_time'] == F.dates[1] and first['exit_time'] == F.dates[6]


def test_the_stop_fills_and_the_chandelier_only_rises_and_stays_under_the_close():
    F = panel(12, 1)
    F.h[3, 0] = 120.0
    F.c[3, 0] = 101.0
    score = np.ones((12, 1))
    r = L4.Rot('R63', k=2.5, trail=True, n=1, band=1, every=50)
    _, tr = L4.simulate(F, score, r, 0, 11)
    t0 = tr.iloc[0]
    # day 3: best 120 - 5 = 115 > close 101 -> the stop sits just under 101, and day 4's low of 100 hits it
    assert t0['exit_reason'] == 'trailing stop' and t0['exit_time'] == F.dates[4]
    F2 = panel(12, 1)
    F2.l[4, 0] = 90.0
    _, tr2 = L4.simulate(F2, score, L4.Rot('R63', k=2.5, n=1, band=1, every=50), 0, 11)
    assert tr2.iloc[0]['exit_reason'] == 'stop'


def test_no_buy_while_the_market_filter_is_off_or_in_a_name_momentum_holds():
    F = panel(12, 2)
    score = np.tile([2.0, 1.0], (12, 1))
    gate = np.zeros(12, dtype=bool)
    eq, tr = L4.simulate(F, score, L4.Rot('R63', n=2, band=2, every=5), 0, 11, gate=gate)
    assert eq.iloc[-1] == 50_000 and len(tr) == 0
    ex = np.zeros((12, 2), dtype=np.int8)
    ex[:, 0] = 1
    eq2, _ = L4.simulate(F, score, L4.Rot('R63', n=1, band=2, every=50), 0, 11, exclude=ex)
    assert eq2.iloc[-1] < 50_000                          # bought S1 (paid the charges), not S0


def test_the_grid_and_neighbours_are_the_registered_ones():
    g = L4.grid()
    assert len(g) == 9 and len({r.label for r in g}) == 9
    names = [n for n, _ in L4.neighbours(g[0])]
    assert names == ['4 slots', '6 slots', 'band 10', 'band 20', 'every 3', 'every 10', '2 ATR', '3 ATR']


def test_scores_use_past_closes_only(monkeypatch):
    from test_swing_lab import _synthetic
    names = [f'X{i}' for i in range(25)]
    raw = _synthetic(names + ['^NSEI'], '2016-07-01', '2022-06-30')
    idx = raw.pop('^NSEI')
    cut = pd.Timestamp('2020-06-30')
    full = L4.scores(L1.build(raw, idx))
    part = L4.scores(L1.build({s: d[d['datetime'] <= cut] for s, d in raw.items()}, idx[idx['datetime'] <= cut]))
    for k in L4.SCORES:
        n = len(part[k])
        assert np.allclose(full[k][:n], part[k], equal_nan=True), k


def test_selection_is_sealed_and_confirmation_runs_on_the_holdout(tmp_path, monkeypatch):
    from nsebot.research import swing_lab3 as L3
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(L3, 'rules', lambda m: [])
    monkeypatch.setattr(L3, 'PLATEAU', 0.0)
    seen = []
    real = L1.build

    def spy(raw, index_df):
        F = real(raw, index_df)
        seen.append(F.dates[-1])
        return F
    monkeypatch.setattr(L1, 'build', spy)
    md = L4.run(str(tmp_path), fetch=_fetch, get_list=lambda: ([f'X{i}' for i in range(40)], 'synthetic'))
    assert seen and all(d <= L1.DISCOVERY_END for d in seen)
    assert '## C · Confirmation' in md and "round 1's ROT3M" in md and '| year (Jul-Jun)' in md
    tr = pd.read_csv(tmp_path / 'swing_lab4_confirm_trades.csv')
    assert len(tr) > 0 and (pd.to_datetime(tr['entry_time']) >= L3.HOLDOUT_FROM).all()
