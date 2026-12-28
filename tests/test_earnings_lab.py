"""Earnings lab: results are dated by NSE's own timestamps, the reaction is
measured before the buy, and the study is sealed like rounds 1-4."""

import numpy as np
import pandas as pd
import pytest

from nsebot.research import earnings_lab as E
from nsebot.research import swing_lab as L1
from nsebot.research import swing_lab3 as L3
from test_swing_holdout import _fetch
from test_swing_lab import fake

FILING = {'symbol': 'ABC', 'isin': 'INE000A01010', 'exchdisstime': '14-Aug-2018 17:14:07',
          'broadCastDate': '14-Aug-2018 17:10:18', 'filingDate': '14-Aug-2018 17:10'}
MEETING = {'bm_symbol': 'XYZ', 'sm_isin': 'INE999Z01019', 'bm_date': '14-Aug-2018', 'bm_purpose': 'Financial Results',
           'bm_desc': 'To consider and approve the financial results for the period ended Jun 30, 2018'}


def test_filings_and_results_meetings_are_parsed_other_meetings_are_not():
    f = E.parse_filings({'data': [FILING, {'symbol': '', 'exchdisstime': 'x'}]})
    assert f == [('ABC', 'INE000A01010', pd.Timestamp('2018-08-14 17:14:07'), 'filing')]
    other = dict(MEETING, bm_symbol='QQQ', bm_purpose='Fund Raising', bm_desc='To consider raising funds')
    later = dict(MEETING, bm_symbol='NEW', bm_purpose='Board Meeting Intimation',
                 bm_desc='to consider and approve the Quarterly Unaudited Financial results')
    m = E.parse_meetings({'data': [MEETING, other, later]})
    assert [x[0] for x in m] == ['XYZ', 'NEW'] and m[0][2] == pd.Timestamp('2018-08-14')
    assert E.parse_filings(None) == [] and E.parse_meetings({'oops': 1}) == []


ANNOUNCEMENT = {'symbol': 'ABC', 'sm_isin': 'INE000A01010', 'exchdisstime': '13-Nov-2026 14:02:11',
                'desc': 'Outcome of Board Meeting',
                'attchmntText': 'ABC Limited has submitted to the Exchange, the financial results for the period ended '
                                'September 30, 2026.'}
INTEGRATED = {'symbol': 'ABC', 'type_Sub': 'Original', 'broadcast_Date': '13-Nov-2026 19:43:11', 'revised_Date': None,
              'qe_Date': '30-SEP-2026', 'consolidated': 'Consolidated'}


def test_announcements_and_integrated_filings_are_parsed_look_alikes_are_not():
    says = lambda t: dict(ANNOUNCEMENT, attchmntText=t)      # noqa: E731
    a = E.parse_announcements([
        ANNOUNCEMENT,
        says('X has submitted to the Exchange, the unaudited financial results for the quarter and half year ended x.'),
        says('X has informed the Exchange about Copy of Newspaper Publication of Unaudited Financial Results for the '
             'quarter ended September 30, 2026.'),
        says('X has informed the Exchange about reasons for Delayed/Non-submission of Financial Results'),
        says('X has submitted the Exchange the Voting Results and the Scrutinizer\'s Report'), says(None)])
    assert len(a) == 2 and a[0] == ('ABC', 'INE000A01010', pd.Timestamp('2026-11-13 14:02:11'), 'announcement')
    old = E.parse_announcements([dict(ANNOUNCEMENT, exchdisstime='-', an_dt='14-Aug-2018 17:10:18')])
    assert old[0][2] == pd.Timestamp('2018-08-14 17:10:18')
    revision = dict(INTEGRATED, type_Sub='Revision', broadcast_Date=None, revised_Date='15-NOV-2026 20:51:20')
    f = E.parse_integrated({'data': [INTEGRATED, revision], 'totalCount': 2})
    assert f == [('ABC', '', pd.Timestamp('2026-11-13 19:43:11'), 'filing')]
    assert E.parse_integrated(None) == [] and E.parse_announcements({'oops': 1}) == []


def test_the_first_moment_a_result_is_public_dates_it():
    """Announced at 14:00 on d5, filed at 19:43, a meeting on the calendar: day 0 is d5.
    The filing alone would say d6; an evening announcement's meeting alone a day early."""
    F = _panel()
    d = F.dates
    at = lambda i, h: pd.Timestamp(d[i]) + pd.Timedelta(hours=h)      # noqa: E731
    ev = pd.DataFrame([('ABC', '', at(5, 19.7), 'filing'), ('ABC', '', at(5, 14), 'announcement'),
                       ('ABC', '', at(5, 0), 'meeting'),
                       ('XYZ', '', at(8, 0), 'meeting'), ('XYZ', '', at(8, 18), 'announcement'),
                       ('OLD', '', at(12, 0), 'meeting')], columns=['symbol', 'isin', 'when', 'source'])
    es = E.event_sessions(F, ev, {}).sort_values('j').reset_index(drop=True)
    assert es.to_dict('records') == [{'t0': 5, 'j': 0, 'source': 'announcement'},
                                     {'t0': 9, 'j': 1, 'source': 'announcement'}, {'t0': 12, 'j': 2, 'source': 'meeting'}]


def test_the_calendar_asks_every_endpoint_for_every_month_and_records_failures():
    asked = []

    def get(url):
        asked.append(url)
        if 'board-meetings' in url and 'from_date=01-08-2018' in url:
            return None
        if 'announcements' in url:
            return []
        return {'data': [FILING]} if 'financial-results' in url else {'data': [MEETING]}
    ev, failed = E.fetch_calendar('2018-07-01', '2018-09-30', get=get, pause=0, retry_wait=0)
    assert len(asked) == 10 and 'from_date=01-07-2018&to_date=31-07-2018' in asked[0]
    assert asked[-1] == asked[5]                                              # the refused month, asked again
    assert failed == [('2018-08', 'meetings')]
    assert set(ev['source']) == {'filing', 'meeting'} and len(ev) == 2       # duplicates collapse
    assert not any('integrated' in u for u in asked)                          # the new list starts in 2025
    asked.clear()
    E.fetch_calendar('2026-11-01', '2026-12-28', get=get, pause=0, retry_wait=0)
    assert sum('integrated-filing-results' in u for u in asked) == 2 and len(asked) == 8


def _panel(T=40, symbols=('ABC', 'XYZ', 'OLD')):
    F = fake(T, len(symbols))
    F.dates = pd.bdate_range('2018-08-01', periods=T)
    F.symbols = list(symbols)
    return F


def test_day_zero_follows_the_dissemination_time_and_meetings_fill_gaps():
    F = _panel()
    d = F.dates
    ev = pd.DataFrame([
        ('ABC', '', pd.Timestamp(d[5]) + pd.Timedelta(hours=14), 'filing'),       # in market hours: day 0 = d5
        ('ABC', '', pd.Timestamp(d[5]) - pd.Timedelta(days=3), 'meeting'),        # same season: dropped
        ('XYZ', '', pd.Timestamp(d[8]) + pd.Timedelta(hours=17), 'filing'),       # after the close: day 0 = d9
        ('ZZZ', 'INE111', pd.Timestamp(d[3]), 'meeting'),                         # renamed: maps by ISIN to OLD
        ('OLD', '', pd.Timestamp(d[12]), 'meeting'),                              # within 20 days of d3: dropped
    ], columns=['symbol', 'isin', 'when', 'source'])
    es = E.event_sessions(F, ev, {'INE111': 'OLD'}).sort_values('j').reset_index(drop=True)
    assert es.to_dict('records') == [{'t0': 5, 'j': 0, 'source': 'filing'}, {'t0': 9, 'j': 1, 'source': 'filing'},
                                     {'t0': 3, 'j': 2, 'source': 'meeting'}]


def test_the_reaction_is_measured_through_day_one_and_the_buy_comes_after():
    F = _panel(T=30, symbols=('ABC',))
    F.c[:, 0] = 100.0
    F.c[6:, 0] = 110.0                                    # the reaction lands on day 1 (session 6)
    F.o[:], F.h[:], F.l[:] = F.c, F.c, F.c
    F.market = pd.Series(np.ones(30), index=F.dates)
    F.elig = np.ones((30, 1), dtype=bool)
    F.pct = np.ones((30, 1))
    F.gate = np.ones(30, dtype=bool)
    F.atr = np.full((30, 1), 2.0)
    et = E.ear_table(F, pd.DataFrame({'t0': [5], 'j': [0], 'source': ['filing']}))
    assert et.loc[0, 't1'] == 6 and et.loc[0, 'ear'] == pytest.approx(0.10)
    _, trades, _ = E.evaluate(F, et, E.ESpec(theta=0.08, hold=10), 0, 29, F.dates[15], None, stress=False)
    assert trades.iloc[0]['entry_time'] == F.dates[7]     # the day-2 open, never earlier
    sig, _, _ = E.signals(F, et, E.ESpec(theta=0.12))
    assert not sig.any()


def test_grid_and_neighbours():
    g = E.grid()
    assert len(g) == 12 and len({s.label for s in g}) == 12
    names = [n for n, _ in E.neighbours(E.ESpec(0.04, None, 20))]
    assert names == ['EAR ≥ 2%', 'EAR ≥ 6%', 'leaders top 30% only', 'hold 15', 'hold 30', 'stop 2 ATR', 'stop 3 ATR']


def _calendar(symbols, start='2017-04-01', end='2023-09-29'):
    rows = []
    for k, s in enumerate(symbols):
        for q in pd.date_range(start, end, freq='QS'):
            rows.append((s, '', q + pd.Timedelta(days=40 + k % 7, hours=11), 'filing'))
    return pd.DataFrame(rows, columns=['symbol', 'isin', 'when', 'source']), []


def test_selection_is_sealed_and_confirmation_runs_on_the_holdout(tmp_path, monkeypatch):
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
    names = [f'X{i}' for i in range(40)]
    md = E.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
               calendar=lambda: _calendar(names), isins={})
    assert seen and all(d <= L1.DISCOVERY_END for d in seen)
    assert '## B · What happens after results' in md and '## E · Confirmation' in md
    tr = pd.read_csv(tmp_path / 'earnings_lab_confirm_trades.csv')
    assert (pd.to_datetime(tr['entry_time']) >= L3.HOLDOUT_FROM).all()
    assert (tmp_path / 'results_calendar.csv').exists()


def test_too_few_dated_results_is_void(tmp_path, monkeypatch):
    monkeypatch.setattr(L1, 'MIN_SCORED', 10)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    names = [f'X{i}' for i in range(40)]
    md = E.run(str(tmp_path), fetch=_fetch, get_list=lambda: (names, 'synthetic'),
               calendar=lambda: _calendar(names[:5]), isins={})
    assert 'VOID' in md and '## C' not in md


def test_a_refused_month_that_answers_the_second_time_is_kept():
    calls = {'n': 0}

    def get(url):
        if 'board-meetings' in url:
            calls['n'] += 1
            return None if calls['n'] == 1 else {'data': [MEETING]}
        return {'data': []}
    ev, failed = E.fetch_calendar('2018-08-01', '2018-08-31', get=get, pause=0, retry_wait=0)
    assert failed == [] and list(ev['symbol']) == ['XYZ']


def test_the_saved_list_stands_in_when_nse_refuses_the_runner(tmp_path, monkeypatch):
    import json

    saved = tmp_path / 'saved.json'
    today = pd.Timestamp.now(tz='Asia/Kolkata').date()
    saved.write_text(json.dumps({'fetched': str(today), 'symbols': [f'S{i}' for i in range(400)]}))
    syms, note = E.current_list(str(tmp_path / 'out'), saved=str(saved), get=lambda url: None)
    assert len(syms) == 400 and 'saved NSE list' in note


def test_a_long_run_of_refusals_ends_the_pass_early():
    asked = []

    def get(url):
        asked.append(url)
        return {'data': [FILING]} if 'from_date=01-01-2018' in url else None
    ev, failed = E.fetch_calendar('2018-01-01', '2018-12-31', get=get, pause=0, retry_wait=0, give_up=4)
    assert len(ev) == 1
    assert len(asked) == 3 + 4 + 4                       # Jan; four refusals; the retry pass stops after four too
    assert len(failed) == 33
