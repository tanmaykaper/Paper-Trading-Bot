"""Earnings book: the confirmed post-results drift held as a broad book. The
same entry as the earnings lab, wider fixed stops, many small positions,
risk per position never above the owner's 1.5% cap, and a confirmation
window no earlier study touched."""

import numpy as np
import pandas as pd
import pytest

from nsebot.research import earnings_book as B
from nsebot.research import earnings_lab as E
from nsebot.research import swing_lab as L1
from nsebot.research import swing_lab3 as L3
from test_earnings_lab import _calendar, _panel
from test_swing_holdout import _fetch


def _one(T=60, dip=None):
    """One leader whose results drew +10% on day 1 (session 6)."""
    F = _panel(T=T, symbols=('ABC',))
    F.c[:, 0] = 100.0
    F.c[6:, 0] = 110.0
    if dip is not None:
        F.c[10:14, 0] = 110.0 * (1 - dip)
    F.o[:], F.h[:], F.l[:] = F.c, F.c, F.c
    F.market = pd.Series(np.ones(T), index=F.dates)
    F.elig = np.ones((T, 1), dtype=bool)
    F.pct = np.ones((T, 1))
    F.gate = np.ones(T, dtype=bool)
    F.atr = np.full((T, 1), 2.0)
    et = E.ear_table(F, pd.DataFrame({'t0': [5], 'j': [0], 'source': ['filing']}))
    return F, et


def test_every_book_risks_at_most_the_owners_cap_per_position():
    for s in B.grid():
        assert s.risk <= 0.015
        assert min(s.risk / s.stop_pct, s.cap) * s.stop_pct <= 0.015 + 1e-12
    assert B.REFERENCE.risk == 0.01 and B.REFERENCE.cap == L3.CAP_PCT


def test_the_book_buys_a_tenth_at_the_day_two_open_with_the_stop_under_day_ones_close():
    F, et = _one()
    s = B.PSpec(theta=0.08, leader=0.70, slots=10, stop_pct=0.15, hold=40)
    sig, stop, _ = B.signals(F, et, s)
    assert sig[6, 0] and stop[6, 0] == pytest.approx(110.0 * 0.85)
    _, trades, _ = B.evaluate(F, et, s, 0, 59, F.dates[30], None, stress=False)
    r = trades.iloc[0]
    px = 110.0 * (1 + 5e-4)
    assert r['entry_time'] == F.dates[7]
    assert r['buy_value'] == pytest.approx(int(0.10 * 50_000 / px) * px)       # the 1/slots cap binds
    assert r['exit_reason'] == 'time' and r['bars_held'] == 40


def test_a_twelve_percent_shakeout_stops_the_old_design_but_not_the_book():
    F, et = _one(dip=0.12)
    old = B.evaluate(F, et, B.REFERENCE, 0, 59, F.dates[30], None, stress=False)[1]
    new = B.evaluate(F, et, B.PSpec(slots=10, stop_pct=0.15), 0, 59, F.dates[30], None, stress=False)[1]
    assert old.iloc[0]['exit_reason'] == 'stop'
    assert new.iloc[0]['exit_reason'] == 'time'


def test_the_reference_is_exactly_the_earnings_lab_design():
    F, et = _one(dip=0.05)
    a = B.evaluate(F, et, B.REFERENCE, 0, 59, F.dates[30], None, stress=False)[1]
    b = E.evaluate(F, et, E.ESpec(theta=0.08, leader=0.70, hold=40), 0, 59, F.dates[30], None, stress=False)[1]
    pd.testing.assert_frame_equal(a, b)


def test_grid_and_neighbours():
    g = B.grid()
    assert len(g) == 16 and len({s.label for s in g}) == 16 and B.REFERENCE not in g
    names = [n for n, _ in B.neighbours(B.PSpec(0.08, 0.70, 10, 0.15, 40, 'F1'))]
    assert names == ['EAR ≥ 6%', 'EAR ≥ 10%', 'leaders top 20%', 'leaders top 40%', 'hold 30', 'hold 50',
                     '7 slots', '13 slots', 'stop 11%', 'stop 19%']


def _run(tmp_path, monkeypatch, cal_from):
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(L3, 'rules', lambda m: [])
    monkeypatch.setattr(L3, 'PLATEAU', 0.0)
    names = [f'X{i}' for i in range(40)]
    return B.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
                 calendar=lambda: _calendar(names, start=cal_from), isins={})


def test_selection_is_sealed_and_the_early_window_trades_only_inside_itself(tmp_path, monkeypatch):
    seen = []
    real = L1.build

    def spy(raw, index_df):
        F = real(raw, index_df)
        seen.append(F.dates[-1])
        return F
    monkeypatch.setattr(L1, 'build', spy)
    md = _run(tmp_path, monkeypatch, '2011-10-01')
    assert seen and all(d <= L1.DISCOVERY_END for d in seen)
    assert '**Selected:' in md and '## C · Confirmation' in md and '**Confirmed:' in md and '## D ·' in md
    tr = pd.to_datetime(pd.read_csv(tmp_path / 'earnings_book_early_trades.csv')['entry_time'])
    assert len(tr) and (tr >= B.EARLY_FROM).all() and (tr <= B.EARLY_END).all()
    late = pd.to_datetime(pd.read_csv(tmp_path / 'earnings_book_late_trades.csv')['entry_time'])
    assert (late >= L3.HOLDOUT_FROM).all()


def test_an_early_window_without_dated_results_is_void(tmp_path, monkeypatch):
    md = _run(tmp_path, monkeypatch, '2017-04-01')
    early = md.split('## C ·')[1].split('## D ·')[0]
    assert 'VOID' in early and '**Confirmed: no — the window is VOID.**' in early


def test_a_runner_nse_refuses_is_void_within_minutes_not_hours(tmp_path, monkeypatch):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(B, 'PRIOR_CALENDAR', str(tmp_path / 'none.csv'))
    asked = []

    def fetch(*a, **k):
        raise AssertionError('no prices are fetched without a calendar')
    md = B.run(str(tmp_path), fetch=fetch, get_list=lambda: ([], 'synthetic'),
               probe=lambda: B.nse_answers(get=lambda url: asked.append(url), wait=0))
    assert 'VOID' in md and 'refused' in md and len(asked) == B.PROBE_TRIES
    assert B.nse_answers(get=lambda url: {'data': []}, wait=0)


def test_the_saved_calendar_carries_the_study_when_nse_refuses(tmp_path, monkeypatch):
    names = [f'X{i}' for i in range(40)]
    _calendar(names, start='2017-04-01')[0].to_csv(tmp_path / 'saved.csv', index=False)
    monkeypatch.setattr(B, 'PRIOR_CALENDAR', str(tmp_path / 'saved.csv'))
    monkeypatch.setattr(E, 'fetch_calendar', lambda *a, **k: (_ for _ in ()).throw(AssertionError('NSE asked')))
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    md = B.run(str(tmp_path / 'out'), fetch=_fetch, get_list=lambda: (names, 'synthetic'), isins={},
               probe=lambda: False)
    assert 'NSE refused this runner' in md
    a, c = md.split('## C ·')[0], md.split('## C ·')[1].split('## D ·')[0]
    assert '| reference — ' in a and 'VOID' not in a                    # selection ran on the saved calendar
    assert 'VOID' in c                                                  # the early window has no dates


def test_nse_is_asked_only_for_the_months_the_saved_calendar_lacks(tmp_path, monkeypatch):
    names = [f'X{i}' for i in range(5)]
    prior = _calendar(names, start='2017-04-01')[0]
    asked = []

    def fetch_calendar(start, end, **k):
        asked.append((pd.Timestamp(start), pd.Timestamp(end)))
        return _calendar(names, start='2011-10-01', end='2017-03-31')
    monkeypatch.setattr(E, 'fetch_calendar', fetch_calendar)
    ev, failed, note = B.calendar_now(pd.Timestamp('2026-12-12'), probe=lambda: True, prior=prior)
    assert asked == [(B.CAL_FROM, pd.Timestamp('2017-03-31'))]
    assert ev['when'].min() < pd.Timestamp('2012-01-01') and len(ev) == len(prior) + 5 * 22
    assert 'fetched from NSE now' in note and failed == []
