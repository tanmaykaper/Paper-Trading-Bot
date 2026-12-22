import json

import numpy as np
import pandas as pd

from nsebot.research import checkpoint
from conftest import daily_frame


def test_base_rates_count_windows_ahead_and_losing():
    idx = pd.bdate_range('2018-07-02', periods=600)
    book = pd.Series(1.02 ** (np.arange(600) / 21), index=idx)          # +2% a month
    mkt = pd.Series(1.01 ** (np.arange(600) / 21), index=idx)           # +1% a month
    ahead, lose, excess = checkpoint.base_rates([book], mkt, 126, start=idx[0])
    assert ahead == 1.0 and lose == 0.0 and excess > 0


def test_flagged_sessions_reads_the_oldest_ca_suspect(tmp_path):
    dates = pd.bdate_range('2026-11-02', periods=15)
    with open(tmp_path / 'state.json', 'w') as fh:
        json.dump({'positions': [{'symbol': 'A', 'meta': {}},
                                 {'symbol': 'B', 'meta': {'ca_suspect': {'date': str(dates[2].date())}}}]}, fh)
    assert checkpoint.flagged_sessions(str(tmp_path), dates) == 12
    assert not checkpoint.latch_tripped(str(tmp_path))
    (tmp_path / 'BREAKER_TRIPPED_momentum').write_text('x')
    assert checkpoint.latch_tripped(str(tmp_path))


def test_a_trip_counts_after_the_latch_file_removed_itself(tmp_path):
    (tmp_path / 'state.json').write_text(json.dumps({'breakers': {'trips': ['2027-01-04']}}))
    assert checkpoint.latch_tripped(str(tmp_path))
    (tmp_path / 'state.json').write_text(json.dumps({'breakers': {'trips': []}}))
    assert not checkpoint.latch_tripped(str(tmp_path))


def test_run_end_to_end_on_fake_sources(tmp_path):
    rng = np.random.default_rng(4)
    dates = pd.bdate_range('2016-07-01', pd.Timestamp.today())
    T = len(dates)
    syms = [f'S{i:03d}' for i in range(40)]

    def frame(sym):
        drift = 0.0002 + 0.00004 * (sum(map(ord, sym)) % 20)
        return daily_frame(300 * np.exp(np.cumsum(rng.normal(drift, 0.018, T))), 400_000.0, start='2016-07-01')

    universe = {s: frame(s) for s in syms}

    def fetch(symbols, start, end):
        out = {s: universe[s] for s in symbols if s in universe}
        if '^NSEI' in symbols:
            out['^NSEI'] = daily_frame(10_000 * np.exp(np.cumsum(np.full(T, 0.0004))), start='2016-07-01')
        return out

    state = tmp_path / 'state'
    state.mkdir()
    pd.DataFrame({'session': ['2026-10-05', '2026-11-02', '2026-11-03', str(dates[-1].date())],
                  'equity': [50_000.0, 45_000.0, 145_000.0, 150_000.0]}).to_csv(state / 'equity.csv', index=False)
    with open(state / 'state.json', 'w') as fh:
        json.dump({'initial_cash': 50_000.0, 'positions': [],
                   'designs': [{'from': str(dates[-3].date()), 'top_n': 15, 'band': 30, 'min_slot': 0.5}],
                   'flows': [{'session': '2026-11-03', 'amount': 100_000.0}]}, fh)
    report = checkpoint.run(str(tmp_path / 'out'), fetch=fetch, get_list=lambda: (syms, 'fake list'),
                            state_dir=str(state), get_funds=lambda: {'Smallcap funds': {
                                'Fund A': pd.Series([10.0, 9.0], index=pd.to_datetime(['2026-10-01', '2026-11-20'])),
                                'Fund B': pd.Series([10.0, 11.0], index=pd.to_datetime(['2026-10-01', '2026-11-20']))}})
    for heading in ('## 1. Does the live bot', '## 2. The V4 forward test', '## 3. What 6, 12 or 24 months',
                    '## 4. The checkpoint'):
        assert heading in report
    assert 'net of ₹1,00,000 moved in' in report or 'net of ₹100,000 moved in' in report
    assert '| Smallcap funds (2): median |' in report and 'share the live sleeve beat' in report
    assert f'B4 (10 names, 15 names from {dates[-3].date()})' in report
    assert '| 6 months | 10 names |' in report and '| 24 months | 15 names |' in report and (tmp_path / 'out' / 'CHECKPOINT.md').exists()


def test_window_return_needs_the_start_covered():
    s = pd.Series([100.0, 110.0, 121.0], index=pd.to_datetime(['2026-10-03', '2026-10-20', '2026-11-20']))
    assert np.isclose(checkpoint.window_return(s, pd.Timestamp('2026-10-05'), pd.Timestamp('2026-11-21')), 0.21)
    assert np.isnan(checkpoint.window_return(s, pd.Timestamp('2026-09-01'), pd.Timestamp('2026-11-21')))
