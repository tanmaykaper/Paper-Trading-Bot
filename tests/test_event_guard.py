"""Event guard: no new swing buys fill on, or just before, a Budget or
election-result session. Dates are known in advance; nothing is fitted."""

import numpy as np
import pandas as pd

from nsebot.research import event_guard as G
from nsebot.research import swing_lab as L1
from test_earnings_lab import _calendar
from test_swing_holdout import _fetch


def test_a_weekend_budget_maps_to_its_session_or_the_next_one():
    dates = pd.bdate_range('2020-01-27', '2020-02-07')            # no Saturday session in this data
    e = {name: day for _, name, day in G.event_sessions(dates)}
    assert e['Budget 2020-21 (Saturday session)'] == pd.Timestamp('2020-02-03')
    with_sat = dates.union([pd.Timestamp('2020-02-01')])
    e = {name: day for _, name, day in G.event_sessions(with_sat)}
    assert e['Budget 2020-21 (Saturday session)'] == pd.Timestamp('2020-02-01')


def test_ev2_blocks_fills_on_the_event_session_and_the_one_before():
    dates = pd.bdate_range('2023-01-23', '2023-02-10')
    e = int(dates.searchsorted(pd.Timestamp('2023-02-01')))
    g = G.guard(dates, 2)
    assert list(np.flatnonzero(~g)) == [e - 2, e - 1]            # signals there would fill on e-1 and e
    assert (~G.guard(dates, 5)).sum() == 5


def test_blocked_lists_baseline_trades_entered_in_the_guarded_stretch():
    dates = pd.bdate_range('2023-01-23', '2023-02-10')
    t = pd.DataFrame({'entry_time': [pd.Timestamp('2023-01-31'), pd.Timestamp('2023-02-01'),
                                     pd.Timestamp('2023-02-02')], 'net_pnl': [1.0, 2.0, 4.0], 'net_ret': [0.1] * 3})
    assert list(G.blocked(t, dates, 2)['net_pnl']) == [1.0, 2.0]


def test_the_study_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(40)]
    md = G.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
               calendar=lambda: _calendar(names, start='2011-10-01'), isins={})
    assert '**Decision (fixed before the run):' in md and '| EV2 |' in md and 'Budget 2018-19' in md
    assert (tmp_path / 'EVENT_GUARD.md').exists()
