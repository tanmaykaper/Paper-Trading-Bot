"""The earnings confirmation tests one fixed hypothesis on the window after discovery."""

import numpy as np
import pandas as pd

from nsebot.research import earnings_confirm as C
from nsebot.research import swing_lab3 as L3
from test_earnings_lab import _calendar
from test_swing_holdout import _fetch


def test_the_verdict_needs_t_both_halves_and_enough_events():
    good = {40: (0.05, 2.5, 80)}
    half = {40: (0.02, 1.0, 40)}
    assert C.judge(good, half, half)
    assert not C.judge({40: (0.05, 1.9, 80)}, half, half)
    assert not C.judge({40: (0.05, 2.5, 59)}, half, half)
    assert not C.judge(good, half, {40: (-0.01, -0.5, 40)})
    assert not C.judge(good, half, {40: (np.nan, np.nan, 0)})


def test_it_runs_only_on_the_window_after_discovery(tmp_path, monkeypatch):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(40)]
    md = C.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
               calendar=lambda: _calendar(names, start='2020-07-01'), isins={})
    assert '## H ·' in md and ('**PASS**' in md or '**FAIL**' in md)
    assert 'Window 2022-07-01' in md
    tr = pd.read_csv(tmp_path / 'earnings_confirm_trades.csv')
    assert (pd.to_datetime(tr['entry_time']) >= L3.HOLDOUT_FROM).all()
