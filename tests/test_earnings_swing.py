"""E1, the earnings swing: the live signal must be the research rule, bar for
bar; the engine must size, rank and exit as tested; the NSE results feed
must never crash a run and must not let a half-fetched calendar trade."""

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

import nsebot.__main__ as cli
import nsebot.data
import nsebot.listing
import nsebot.results_feed as feed
from nsebot.__main__ import main
from nsebot.broker.paper import PaperBroker
from nsebot.config import MAX_RISK_PCT, SWING_STRATEGIES, EarningsSignalConfig, swing_earnings_config
from nsebot.engine import DailyMarket, SwingEngine
from nsebot.ledger import Ledger
from nsebot.research import earnings_book as B
from nsebot.research import earnings_lab as E
from nsebot.research import swing_lab as lab
from nsebot.research.diagnosis import adjusted, ca_events
from nsebot.research.experiments import Panel
from nsebot.risk.conviction import technical_grade
from nsebot.risk.exits import Position, evaluate
from nsebot.sentiment import NeutralProvider
from nsebot.signals import EarningsSignalEngine, Signal
from test_leader import WideProvider, universe


def calendar(frames, every=40, first=260, after_close_every=3):
    """A results date for every name every `every` sessions; some after 15:30."""
    rows = []
    for k, (s, df) in enumerate(frames.items()):
        days = pd.to_datetime(df['datetime'])
        for n, i in enumerate(range(first + k % 9, len(days) - 2, every)):
            hour = 17 if n % after_close_every == 0 else 11
            rows.append((s, '', days.iloc[i] + pd.Timedelta(hours=hour), 'filing'))
    return pd.DataFrame(rows, columns=['symbol', 'isin', 'when', 'source'])


# ═════════════════════════════════════════════════════════════════════════════
# The signal is the research rule
# ═════════════════════════════════════════════════════════════════════════════
def test_the_live_signal_is_the_research_rule_on_every_bar():
    frames, index = universe()
    cal = calendar(frames)
    P = Panel(frames)
    F = lab.Lab(P, adjusted(P, ca_events(P)))
    et = E.ear_table(F, E.event_sessions(F, cal, {}))
    spec = B.PSpec(theta=0.0, leader=0.70, slots=10, stop_pct=0.15, hold=40, filt='F0')
    want, stop, order = B.signals(F, et, spec)

    m = DailyMarket(frames, index, EarningsSignalEngine(EarningsSignalConfig(theta=0.0, min_scored=1), calendar=cal))
    got = np.zeros_like(want)
    got_stop = np.full(want.shape, np.nan)
    col = {s: j for j, s in enumerate(P.symbols)}
    row = {d: i for i, d in enumerate(P.dates)}
    for s, f in m.feats.items():
        for d, ok, st in zip(f.index, f['signal'].to_numpy(), f['stop'].to_numpy()):
            got[row[d], col[s]] = ok
            got_stop[row[d], col[s]] = st
    assert want.sum() >= 30                                   # the comparison has teeth
    assert (got == want).all()
    assert np.allclose(got_stop[want], stop[want])
    t = int(np.argmax(want.sum(axis=1)))                      # ...and the reaction ranking is the research's
    live = [s.symbol for s in m.signals(P.dates[t])]
    assert live == [P.symbols[j] for j in np.argsort(-order[t], kind='stable') if want[t, j]]
    assert len(m.engine.events) == len(et)


def test_the_reaction_threshold_and_the_leader_cut_bind():
    frames, index = universe()
    cal = calendar(frames)
    loose = DailyMarket(frames, index, EarningsSignalEngine(EarningsSignalConfig(theta=-1.0, leader_frac=1.0,
                                                                                min_scored=1), calendar=cal))
    live = DailyMarket(frames, index, EarningsSignalEngine(EarningsSignalConfig(min_scored=1), calendar=cal))
    n_loose = sum(int(f['signal'].sum()) for f in loose.feats.values())
    n_live = sum(int(f['signal'].sum()) for f in live.feats.values())
    assert 0 < n_live < n_loose
    for f in live.feats.values():
        s = f['signal']
        assert (f.loc[s, 'ear'] >= 0.04).all() and (f.loc[s, 'leader_pct'] >= 0.70).all()
        assert np.allclose(f.loc[s, 'stop'], f.loc[s, 'close'] * 0.85)


def test_no_calendar_means_no_signal():
    frames, index = universe()
    m = DailyMarket(frames, index, EarningsSignalEngine(EarningsSignalConfig(min_scored=1), calendar=None))
    assert not any(f['signal'].any() for f in m.feats.values())


def test_the_features_use_no_future_bars():
    frames, index = universe()
    cal = calendar(frames)
    eng = lambda: EarningsSignalEngine(EarningsSignalConfig(theta=0.0, min_scored=1), calendar=cal)  # noqa: E731
    full = DailyMarket(frames, index, eng())
    cut = pd.Timestamp(full.dates[450])
    part = DailyMarket({s: d[d['datetime'] <= cut] for s, d in frames.items()}, index[index['datetime'] <= cut],
                       eng())
    cols = ['signal', 'ear', 'leader_pct', 'stop']
    for s, f in part.feats.items():
        pd.testing.assert_frame_equal(f.loc[:cut, cols], full.feats[s].loc[:cut, cols])


def test_quality_points_for_the_earnings_tier():
    def sig(**f):
        return Signal('X', 'swing', 'LONG', 'earnings_drift', pd.Timestamp('2027-01-01'), 100, 85, 2, 0.05, f)
    assert technical_grade(sig(trend_aligned=True, top_leader=True, strong_reaction=True))[0] == 'A+'
    assert technical_grade(sig(trend_aligned=True, strong_reaction=True))[0] == 'A'
    assert technical_grade(sig(strong_close=True, strong_volume=True))[0] == 'B'     # L1/S5 points do not count


# ═════════════════════════════════════════════════════════════════════════════
# Config: the tested sizing and exits, inside the owner's risk rules
# ═════════════════════════════════════════════════════════════════════════════
def test_e1_risks_at_most_the_owners_cap_and_holds_forty_sessions():
    cfg = swing_earnings_config()
    z = cfg.swing_sizing
    assert z.sizing_mode == 'fixed_risk' and z.base_risk_pct == MAX_RISK_PCT == 0.015 and z.risk_cap_pct <= 0.015
    assert z.max_positions == 10 and z.max_position_pct == 0.10 and z.max_portfolio_heat_pct == 0.15
    assert not z.use_regime_entries and not z.use_regime_size and z.max_cost_r == 0.15
    assert cfg.swing_breakers.max_consecutive_losses == 3 and cfg.swing_breakers.resume_size_mult == 0.5
    assert set(SWING_STRATEGIES) == {'pullback', 'leader', 'earnings'}
    p = Position('X', 'swing', 'LONG', 10, 100.0, 85.0, 85.0, pd.Timestamp('2027-01-01'), 2.0)
    big = {'open': 140, 'high': 150, 'low': 139, 'close': 148, 'datetime': pd.Timestamp('2027-01-05')}
    assert evaluate(p, big, cfg.swing_exits, atr=2.0).action == 'HOLD'          # no trail, no target
    p.bars_held = 39
    assert evaluate(p, big, cfg.swing_exits).reason == 'max hold 40 bars'


def one_event_world(dip=None):
    """40 liquid names; S00, a leader, reports at 11:00 on session 300 and jumps 12% by
    day 1 (session 301); optionally dips `dip` below day 1's close later."""
    frames, index = universe(n=40, days=420, seed=5)
    df = frames['S00'].copy()
    c = df['close'].to_numpy().copy()
    c[:300] *= np.exp(np.linspace(-1.0, 0.0, 300))          # a leader: up strongly over the year before
    base = c[299]
    c[300:] = base * 1.06
    c[301:] = base * 1.12 * np.exp(np.cumsum(np.full(len(c) - 301, 0.0005)))
    if dip is not None:
        c[310:314] = base * 1.12 * (1 - dip)
    df['close'], df['open'] = c, c
    df['high'], df['low'] = c * 1.001, c * 0.999
    df['volume'] = 2e6
    frames['S00'] = df
    cal = pd.DataFrame([('S00', '', df['datetime'].iloc[300] + pd.Timedelta(hours=11), 'filing')],
                       columns=['symbol', 'isin', 'when', 'source'])
    return frames, index, cal


def run_engine(tmp_path, frames, index, cal, until):
    cfg = dataclasses.replace(swing_earnings_config(), earnings=EarningsSignalConfig(min_scored=1))
    L = Ledger(str(tmp_path), 'swing', 50_000.0)
    eng = SwingEngine(cfg, PaperBroker(slippage_bps=5), L, workdir=str(tmp_path), log=lambda m: None,
                      sentiment=NeutralProvider())
    m = DailyMarket(frames, index, EarningsSignalEngine(cfg.earnings, calendar=cal))
    reps = [eng.run(m, d) for d in m.dates[290:until]]
    return reps, L, m


def test_the_engine_buys_at_day_two_open_and_sells_after_forty_sessions(tmp_path):
    frames, index, cal = one_event_world()
    reps, L, m = run_engine(tmp_path, frames, index, cal, 360)
    d = m.dates
    placed = [r for r in reps if r['placed']]
    assert placed[0]['asof'] == str(d[301].date())                             # signal at day 1's close
    t = L.closed_trades()
    t = t[t['symbol'] == 'S00'].iloc[0]
    assert pd.Timestamp(t['entry_time']).normalize() == d[302]                 # filled at day 2's open
    assert t['exit_reason'] == 'max hold 40 bars'
    assert pd.Timestamp(t['exit_time']).normalize() == d[341]                  # at the 40th session's close
    # (the research sold at the next morning's open; a time exit needs no price, so this is not look-ahead)
    day1 = frames['S00']['close'].iloc[301]
    assert t['initial_stop'] == pytest.approx(day1 * 0.85, rel=2e-3)          # 15% under day 1's close (ticked)
    assert t['qty'] * t['entry_price'] <= 0.10 * 50_000 * 1.001                # a tenth of the sleeve at most


def test_a_twelve_percent_shakeout_does_not_stop_the_trade(tmp_path):
    frames, index, cal = one_event_world(dip=0.12)
    _, L, _ = run_engine(tmp_path, frames, index, cal, 360)
    t = L.closed_trades()
    assert t[t['symbol'] == 'S00'].iloc[0]['exit_reason'] == 'max hold 40 bars'


# ═════════════════════════════════════════════════════════════════════════════
# The NSE results feed
# ═════════════════════════════════════════════════════════════════════════════
REAL_NSE_EQUITIES = nsebot.listing.nse_equities
FILING = {'symbol': 'ABC', 'isin': 'INE000A01010', 'exchdisstime': '04-Dec-2026 17:14:07'}


def test_the_feed_merges_new_results_into_the_saved_calendar(tmp_path):
    get = lambda url: {'data': [FILING]} if 'financial-results' in url else {'data': []}      # noqa: E731
    cal, st = feed.refresh(str(tmp_path), '2026-12-11', get=get, pause=0, retry_wait=0)
    assert st.ok and st.added == 1 and list(cal['symbol']) == ['ABC']
    again, st = feed.refresh(str(tmp_path), '2026-12-12', get=get, pause=0, retry_wait=0)
    assert st.ok and st.added == 0 and len(again) == 1                         # no duplicates
    assert len(feed.load(os.path.join(str(tmp_path), feed.CACHE))) == 1


def test_a_run_that_learns_nothing_leaves_the_file_unchanged(tmp_path):
    """Over the Christmas holiday three commits reshuffled 2,100 rows and added none."""
    path = tmp_path / feed.CACHE
    feed.refresh(str(tmp_path), '2026-12-11', get=_nse(58), pause=0, retry_wait=0)
    before = path.read_text()
    backwards = lambda url: list(reversed(_nse(58)(url))) if isinstance(_nse(58)(url), list) else {'data': []}  # noqa: E731
    _, st = feed.refresh(str(tmp_path), '2026-12-11', get=backwards, pause=0, retry_wait=0)
    assert st.added == 0 and path.read_text() == before
    twice = [dict(FILING, exchdisstime=f'04-Dec-2026 {t}') for t in ('17:40:00', '17:14:07')]      # filed twice
    get = lambda url: {'data': twice} if 'financial-results' in url and '12-2026' in url else {'data': []}  # noqa: E731
    cal, st = feed.refresh(str(tmp_path), '2026-12-11', get=get, pause=0, retry_wait=0)
    assert st.added == 1 and cal.loc[cal['source'] == 'filing', 'when'].tolist() == [pd.Timestamp('2026-12-04 17:14:07')]


def test_a_refused_feed_keeps_the_calendar_and_says_so(tmp_path):
    ok = lambda url: {'data': [FILING]} if 'financial-results' in url else {'data': []}     # noqa: E731
    feed.refresh(str(tmp_path), '2026-12-11', get=ok, pause=0, retry_wait=0)
    cal, st = feed.refresh(str(tmp_path), '2026-12-12', get=lambda url: None, pause=0, retry_wait=0)
    assert not st.ok and 'refused' in st.detail and len(cal) == 1

    def boom(url):
        raise RuntimeError('network down')
    cal, st = feed.refresh(str(tmp_path), '2026-12-13', get=boom, pause=0, retry_wait=0)
    assert not st.ok and len(cal) == 1                                        # never raises


def _nse(announced):
    """NSE in a results season: 60 companies met on 12 Nov 2026, `announced` of them are timed."""
    def get(url):
        if 'to_date=30-11-2026' not in url:
            return []
        if 'board-meetings' in url:
            return [{'bm_symbol': f'C{i}', 'sm_isin': '', 'bm_date': '12-Nov-2026', 'bm_purpose': 'Financial Results'}
                    for i in range(60)]
        if 'announcements' in url:
            return [{'symbol': f'C{i}', 'sm_isin': '', 'exchdisstime': '12-Nov-2026 18:05:00',
                     'attchmntText': f'C{i} has submitted to the Exchange, the financial results for the period ended x.'}
                    for i in range(announced)]
        return {'data': []}
    return get


def test_an_almost_empty_answer_is_not_a_healthy_feed(tmp_path):
    """Dec 2026: NSE answered every request, but results had moved to another list."""
    _, st = feed.refresh(str(tmp_path / 'a'), '2026-12-11', get=_nse(1), pause=0, retry_wait=0)
    assert st.ok and 'only 2% of the 60 results' in st.warning
    cal, st = feed.refresh(str(tmp_path / 'b'), '2026-12-11', get=_nse(58), pause=0, retry_wait=0)
    assert st.ok and st.warning == '' and '97% of 60 results timed' in st.detail
    assert set(cal['source']) == {'meeting', 'announcement'}
    _, st = feed.refresh(str(tmp_path / 'c'), '2026-11-14', get=_nse(0), pause=0, retry_wait=0)
    assert st.warning == ''                                       # two days after the meetings: too early to judge


# ═════════════════════════════════════════════════════════════════════════════
# The daily command
# ═════════════════════════════════════════════════════════════════════════════
def _state(tmp_path):
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'sleeves.json').write_text(json.dumps({'swing': {'status': 'shadow', 'capital': 50000,
                                                              'strategy': 'earnings'}}))
    return state


def _wire(monkeypatch, tmp_path, ok, last_chance, warning=''):
    monkeypatch.setattr(nsebot.data, 'YahooProvider', WideProvider)
    monkeypatch.setattr(nsebot.listing, 'nse_equities',
                        lambda *a, **k: ([f'S{k:02d}' for k in range(40)], 'test list'))
    monkeypatch.setitem(SWING_STRATEGIES, 'earnings',
                        lambda: dataclasses.replace(swing_earnings_config(), earnings=EarningsSignalConfig(min_scored=10)))
    cal = pd.DataFrame(columns=feed.COLUMNS)
    monkeypatch.setattr(feed, 'refresh', lambda folder, today, **k: (cal, feed.FeedStatus(ok, 'test feed', warning=warning)))
    monkeypatch.setattr(cli, '_last_chance', lambda now=None: last_chance)
    seen = []
    real = SwingEngine.run
    monkeypatch.setattr(SwingEngine, 'run', lambda self, m, a: seen.append(
        (self.strategy, type(m.engine).__name__, m.engine.calendar is not None)) or real(self, m, a))
    monkeypatch.chdir(tmp_path)
    return seen


def test_the_swing_command_runs_e1_with_the_feed(tmp_path, monkeypatch):
    seen = _wire(monkeypatch, tmp_path, ok=True, last_chance=False, warning='hardly any result is timed')
    state = _state(tmp_path)
    summary = tmp_path / 'summary.md'
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(summary))
    assert main(['swing', '--state', str(state)]) == 0
    assert seen == [('earnings', 'EarningsSignalEngine', True)]
    assert '(not applied: this strategy was tested without it)' in summary.read_text()
    assert '⚠️ **hardly any result is timed**' in summary.read_text()
    assert json.loads((state / 'shadow' / 'swing' / 'state.json').read_text())['last_processed']


def test_a_failed_feed_leaves_the_session_to_a_later_run(tmp_path, monkeypatch):
    seen = _wire(monkeypatch, tmp_path, ok=False, last_chance=False)
    state = _state(tmp_path)
    assert main(['swing', '--state', str(state)]) == 0
    assert seen == [] and not os.path.exists(state / 'shadow' / 'swing' / 'state.json')


def test_on_the_last_run_a_failed_feed_processes_the_session_without_new_entries(tmp_path, monkeypatch):
    seen = _wire(monkeypatch, tmp_path, ok=False, last_chance=True)
    state = _state(tmp_path)
    assert main(['swing', '--state', str(state)]) == 0
    assert seen == [('earnings', 'EarningsSignalEngine', False)]
    assert json.loads((state / 'shadow' / 'swing' / 'state.json').read_text())['last_processed']


def test_the_last_chance_is_the_morning_before_the_open(monkeypatch):
    monkeypatch.delenv('GITHUB_EVENT_NAME', raising=False)
    assert cli._last_chance(pd.Timestamp('2026-12-15 08:13', tz='Asia/Kolkata'))
    assert not cli._last_chance(pd.Timestamp('2026-12-14 17:13', tz='Asia/Kolkata'))
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'workflow_dispatch')
    assert cli._last_chance(pd.Timestamp('2026-12-14 17:13', tz='Asia/Kolkata'))


def test_when_nse_refuses_the_list_swing_uses_momentums_saved_copy(tmp_path, monkeypatch):
    seen = _wire(monkeypatch, tmp_path, ok=True, last_chance=False)
    real = REAL_NSE_EQUITIES
    monkeypatch.setattr(nsebot.listing, 'nse_equities', lambda *a, **k: real(*a, get=lambda url: None, **k))
    state = _state(tmp_path)
    (state / 'momentum').mkdir()
    today = str(pd.Timestamp.now(tz='Asia/Kolkata').date())
    (state / 'momentum' / 'nse_equity_list.json').write_text(json.dumps(
        {'fetched': today, 'series': ['EQ', 'BE', 'BZ'], 'symbols': [f'S{k:02d}' for k in range(40)]}))
    monkeypatch.setattr(nsebot.listing, 'MIN_SYMBOLS', 40)
    assert main(['swing', '--state', str(state)]) == 0
    assert seen == [('earnings', 'EarningsSignalEngine', True)]
    assert not (state / 'shadow' / 'swing' / 'nse_equity_list.json').exists()
