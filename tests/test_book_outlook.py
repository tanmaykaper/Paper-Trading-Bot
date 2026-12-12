"""Book outlook: three whole books replayed over 2014-2026 and every
six-month stretch measured. Nothing is chosen; the designs are fixed."""

import numpy as np
import pandas as pd

from nsebot.research import book_outlook as O
from nsebot.research import swing_lab as L1
from test_earnings_lab import _calendar
from test_swing_holdout import _fetch


def test_spread_measures_every_six_month_stretch():
    eq = pd.Series(np.linspace(100, 200, 300), index=pd.bdate_range('2020-01-01', periods=300))
    s = O.spread(eq)
    assert s['n'] == 300 - O.SIX_MONTHS and s['loss'] == 0.0
    assert s['p10'] <= s['med'] <= s['p90']
    assert O.spread(eq.iloc[:100]) is None


def test_windows_chain_without_double_counting_the_seam():
    a = pd.Series([100.0, 110.0, 121.0], index=pd.to_datetime(['2017-06-28', '2017-06-29', '2017-06-30']))
    b = pd.Series([50.0, 55.0], index=pd.to_datetime(['2017-07-12', '2017-07-13']))
    c = O.chain([{'A': a}, {'A': b}], 'A')
    assert c.iloc[-1] == 1.1 ** 3 and len(c) == 3
    assert len(O.chain([{'A': a}], 'C')) == 0


def test_the_outlook_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(40)]
    monkeypatch.setattr(O, 'SWING_UNIVERSE', names[:15])
    md = O.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
               calendar=lambda: _calendar(names, start='2011-10-01'), isins={})
    assert '## Every six-month stretch' in md and 'In rupees on ₹1,44,040' in md
    for k in O.BOOKS:
        assert f'| {k} · ' in md
    assert (tmp_path / 'BOOK_OUTLOOK.md').exists()
