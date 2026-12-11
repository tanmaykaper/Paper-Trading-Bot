"""The S5 swing revival: the pullback-reversal signal, fixed-fractional sizing,
and the engine's sentiment / conviction / governor wiring. Plus the shadow
sleeve plumbing that keeps it off the real book until it has earned it."""

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

import nsebot.data
from nsebot.__main__ import main
from nsebot.broker.paper import PaperBroker
from nsebot.config import (MAX_RISK_PCT, BotConfig, swing_pullback_breakers, swing_pullback_config,
                           swing_pullback_exits, swing_pullback_sizing, tightened)
from nsebot.engine import DailyMarket, MomentumEngine, MomentumMarket, SwingEngine
from nsebot.ledger import Ledger
from nsebot.risk.governor import RiskGovernor
from nsebot.risk.sizing import estimate_edge, round_trip_cost, size_position
from nsebot.sentiment import NeutralProvider, SentimentReading
from nsebot.signals import PullbackSignalEngine
from conftest import daily_frame
from test_momentum import small_cfg, small_world

SESSIONS = [str(d.date()) for d in pd.bdate_range('2027-01-01', periods=40)]


# ═════════════════════════════════════════════════════════════════════════════
# World: an uptrend, a 10% fall in 3 sessions, then a reversal bar
# ═════════════════════════════════════════════════════════════════════════════
def pullback_frame(n_trend=260, rev_vol=2.0, wick=1.004, seed=5, after=8, start='2025-01-01'):
    """A+ by default (trend aligned, volume 2x, close near the high).
    rev_vol 1.3 -> A (volume not strong); plus wick 1.03 -> B (weak close);
    rev_vol 1.0 -> no trigger at all."""
    rng = np.random.default_rng(seed)
    trend = 300 * np.exp(np.cumsum(rng.normal(0.002, 0.015, n_trend)))
    last = trend[-1]
    closes = np.r_[trend, [last * 0.965, last * 0.93, last * 0.90], [last * 0.945],
                   last * (0.95 + 0.01 * np.arange(after))]
    vol = np.full(len(closes), 300_000.0)
    i = n_trend + 3
    vol[i] *= rev_vol
    df = daily_frame(closes, vol, start=start)
    df['open'] = df['close'].shift(1).fillna(df['close'])
    df['high'] = df[['open', 'close']].max(axis=1) * 1.004
    df['low'] = df[['open', 'close']].min(axis=1) * 0.996
    df.loc[i, 'high'] = df.loc[i, 'close'] * wick
    return df, i


def world(**kw):
    df, i = pullback_frame(**kw)
    index = daily_frame(20000 * np.exp(np.cumsum(np.full(len(df), 0.0008))))
    market = DailyMarket({'PB': df}, index, PullbackSignalEngine())
    return market, market.dates[i]


# ═════════════════════════════════════════════════════════════════════════════
# Signal
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize('kw, points', [({}, 3), ({'rev_vol': 1.3}, 2), ({'rev_vol': 1.3, 'wick': 1.03}, 1)])
def test_the_reversal_bar_after_a_pullback_signals_with_its_quality_points(kw, points):
    df, i = pullback_frame(**kw)
    sigs = PullbackSignalEngine().scan({'PB': df}, asof=df['datetime'].iloc[i])
    assert [s.symbol for s in sigs] == ['PB']
    s = sigs[0]
    assert s.trigger == 'pullback_reversal' and s.ref_price == pytest.approx(df['close'].iloc[i])
    assert sum(s.features[p] for p in ('trend_aligned', 'strong_volume', 'strong_close')) == points
    assert 0.025 <= 1 - s.stop / s.ref_price <= 0.10                     # ATR stop, clipped to 2.5%-10%


def test_no_volume_expansion_no_signal_and_no_signal_on_other_bars():
    df, i = pullback_frame(rev_vol=1.0)
    assert not PullbackSignalEngine().features(df)['signal'].any()
    df, i = pullback_frame()
    assert list(np.flatnonzero(PullbackSignalEngine().features(df)['signal'].values)) == [i]


def test_a_fall_below_the_long_term_trend_is_not_a_pullback():
    df, i = pullback_frame()
    crash = df.copy()
    k = i - 3
    crash.loc[k:, ['open', 'high', 'low', 'close']] *= 0.5               # a 50% collapse is a broken trend
    assert not PullbackSignalEngine().features(crash)['uptrend'].iloc[i]
    assert not PullbackSignalEngine().features(crash)['signal'].iloc[i]


def test_features_use_no_future_bars():
    """Every feature on bar t is identical whether or not later bars exist."""
    df, i = pullback_frame()
    full = PullbackSignalEngine().features(df)
    for t in (i - 2, i, i + 3):
        cut = PullbackSignalEngine().features(df.iloc[:t + 1].copy())
        pd.testing.assert_series_equal(cut.iloc[-1], full.iloc[t], check_names=False)


# ═════════════════════════════════════════════════════════════════════════════
# Sizing: fixed fractional risk, only ever scaled down
# ═════════════════════════════════════════════════════════════════════════════
EDGE = estimate_edge(swing_pullback_sizing())


def size(**kw):
    args = dict(equity=50_000.0, cash=50_000.0, entry=500.0, stop=450.0, edge=EDGE)
    args.update(kw)
    return size_position(swing_pullback_sizing(), **args)


def test_one_percent_of_equity_is_risked_per_trade():
    d = size()                                       # risk ₹50/share; 1% of ₹50,000 = ₹500
    assert d.qty == 10 and d.risk_rupees == 500.0 and d.risk_pct == 0.01 and d.binding == 'fixed risk'


def test_recovery_halves_the_risk_and_a_kill_sizes_nothing():
    assert size(governor_mult=0.5).qty == 5
    assert size(governor_mult=0.0).qty == 0
    big = dict(equity=500_000.0, cash=500_000.0)
    assert size(**big).qty == 100
    assert size(breaker_mult=0.5, governor_mult=0.5, **big).qty == 25  # the cuts compound, never offset
    # At a quarter of ₹50,000 x 1% the round trip would cost 0.19R: skipped, not taken small.
    assert size(breaker_mult=0.5, governor_mult=0.5).binding == 'costs vs risk'


@pytest.mark.parametrize('kw', [{'governor_mult': 1.5}, {'breaker_mult': 2.0}, {'regime_mult': 1.01},
                                {'governor_mult': -0.1}])
def test_no_multiplier_can_size_up(kw):
    with pytest.raises(ValueError):
        size(**kw)


def test_the_base_risk_cannot_be_configured_above_one_and_a_half_percent():
    assert MAX_RISK_PCT == 0.015
    ok = dataclasses.replace(swing_pullback_sizing(), base_risk_pct=0.015)
    assert size_position(ok, equity=50_000.0, cash=50_000.0, entry=500.0, stop=450.0, edge=EDGE).qty == 15
    bad = dataclasses.replace(swing_pullback_sizing(), base_risk_pct=0.02)
    with pytest.raises(ValueError):
        size_position(bad, equity=50_000.0, cash=50_000.0, entry=500.0, stop=450.0, edge=EDGE)


def test_risk_per_trade_never_exceeds_the_cap_for_any_input():
    rng = np.random.default_rng(0)
    cfg = swing_pullback_sizing()
    for _ in range(500):
        eq = rng.uniform(5_000, 500_000)
        entry = rng.uniform(20, 5_000)
        stop = entry * (1 - rng.uniform(0.005, 0.2))
        d = size_position(cfg, equity=eq, cash=eq * rng.uniform(0, 1), entry=entry, stop=stop, edge=EDGE,
                          breaker_mult=rng.choice([1.0, 0.5]), governor_mult=rng.choice([1.0, 0.5, 0.0]))
        assert d.qty >= 0 and d.risk_rupees <= eq * cfg.base_risk_pct + 1e-6
        assert d.notional <= eq * cfg.max_position_pct + 1e-6


def test_concentration_and_cash_cap_a_tight_stop():
    d = size(equity=200_000.0, cash=200_000.0, stop=485.0)   # 133 shares by risk, 120 by the 30% cap
    assert d.binding == 'concentration' and d.qty == 120
    d = size(equity=200_000.0, cash=20_000.0, stop=485.0)
    assert d.binding == 'buying power' and d.qty == 40


def test_a_trade_whose_charges_eat_too_much_of_its_risk_is_skipped():
    d = size(entry=500.0, stop=495.0)                # 1% stop: round-trip charges are ~0.4R
    assert d.qty == 0 and d.binding == 'costs vs risk'
    assert round_trip_cost(30 * 500.0) > 0.15 * 30 * 5.0
    # Real charges, not a flat guess: STT 0.1% each leg, stamp, exchange, SEBI, GST and the DP
    # charge, plus 5 bps of slippage a side -> about 0.34% of notional on ₹1 lakh.
    assert 300 < round_trip_cost(100_000.0) < 400
    assert round_trip_cost(100_000.0, slippage_bps=15.0) - round_trip_cost(100_000.0) == pytest.approx(200.0)


# ═════════════════════════════════════════════════════════════════════════════
# Exits and breakers: losing streaks cut risk; stress only tightens
# ═════════════════════════════════════════════════════════════════════════════
def test_the_swing_window_is_two_to_ten_sessions_with_a_dead_trade_exit():
    x = swing_pullback_exits()
    assert x.max_hold_bars == 10 and x.stagnation_bars == 5 and x.exit_above_ema == 0
    t = tightened(x)
    assert t.trail_atr_mult < x.trail_atr_mult and t.breakeven_at_r < x.breakeven_at_r
    assert t.trail_tight_atr_mult < x.trail_tight_atr_mult and t.max_hold_bars == x.max_hold_bars
    with pytest.raises(ValueError):
        tightened(x, atr_factor=1.5)


def test_a_losing_streak_only_reduces_size():
    b = swing_pullback_breakers()
    assert b.max_consecutive_losses == 3 and 0 < b.resume_size_mult < 1


# ═════════════════════════════════════════════════════════════════════════════
# Engine: locks, sentiment, conviction and the governor
# ═════════════════════════════════════════════════════════════════════════════
class FixedSentiment:
    def __init__(self, **by_symbol):
        self.by, self.calls = by_symbol, []

    def read(self, symbols, session):
        self.calls.append(list(symbols))
        return {s: self.by.get(s) or SentimentReading(s, str(session), 'no_news') for s in symbols}


class Boom:
    def read(self, symbols, session):
        raise AssertionError('must not be called')


def governor_at(equity_path):
    gov = RiskGovernor()
    for s, eq in zip(SESSIONS, equity_path):
        gov.observe(s, eq)
    return lambda asof, eq: gov.directive()


def s5(root, sentiment=None, governor=None, exclude=None, cash=50_000.0):
    L = Ledger(str(root), 'swing', cash)
    eng = SwingEngine(swing_pullback_config(), PaperBroker(slippage_bps=5), L, workdir=str(root),
                      log=lambda m: None, sentiment=sentiment, governor=governor, exclude=exclude)
    return eng, L


def test_s5_places_an_a_plus_setup_at_one_percent_risk(tmp_path):
    market, t = world()
    eng, L = s5(tmp_path, sentiment=NeutralProvider())
    rep = eng.run(market, t)
    assert [p[0] for p in rep['placed']] == ['PB']
    spec = L.state['pending'][0]['spec']
    assert spec['meta']['trigger'] == 'pullback_reversal|A+'
    assert spec['meta']['risk_pct'] == pytest.approx(0.01, abs=0.002)
    assert rep['conviction'] == [('PB', 'A+')]


def test_momentum_holdings_are_locked_out_of_the_swing_sleeve(tmp_path):
    market, t = world()
    eng, L = s5(tmp_path, sentiment=FixedSentiment(), exclude=lambda asof: {'PB'})
    rep = eng.run(market, t)
    assert not rep['placed']
    assert ('PB', 'held or being bought by the momentum sleeve') in rep['declined']


def test_a_sentiment_veto_blocks_the_entry(tmp_path):
    market, t = world()
    veto = SentimentReading('PB', 'x', 'ok', -0.6, 0.7, 5, True, '2 recent litigious/regulatory headlines')
    eng, L = s5(tmp_path, sentiment=FixedSentiment(PB=veto))
    rep = eng.run(market, t)
    assert not rep['placed'] and any('sentiment veto' in why for _, why in rep['declined'])


def test_confirming_sentiment_lifts_a_setup_over_the_recovery_bar(tmp_path):
    good = SentimentReading('PB', 'x', 'ok', 0.4, 0.7, 5)
    recovery = governor_at([150_000, 139_000])
    market, t = world(rev_vol=1.3)                                   # technical A
    rep = s5(tmp_path / 'a', sentiment=FixedSentiment(), governor=recovery)[0].run(market, t)
    assert not rep['placed'] and any('below A+ (RECOVERY)' in why for _, why in rep['declined'])
    rep = s5(tmp_path / 'b', sentiment=FixedSentiment(PB=good), governor=recovery)[0].run(market, t)
    assert [p[0] for p in rep['placed']] == ['PB']                   # A + confirmation = A+


def test_recovery_halves_the_size_of_the_same_trade(tmp_path):
    market, t = world()
    normal = s5(tmp_path / 'n', NeutralProvider(), governor_at([150_000]))
    recov = s5(tmp_path / 'r', NeutralProvider(), governor_at([150_000, 139_000]))
    qn = normal[0].run(market, t)['placed'][0][1]
    qr = recov[0].run(market, t)['placed'][0][1]
    assert qn >= 4 and abs(qr - qn / 2) <= 1
    assert recov[1].state['tighten_trails'] and not normal[1].state['tighten_trails']


def test_a_kill_halts_entries_before_any_candidate_is_graded(tmp_path):
    market, t = world()
    killed = governor_at([150_000, 130_000])
    eng, L = s5(tmp_path, sentiment=Boom(), governor=killed)
    rep = eng.run(market, t)
    assert not rep['placed'] and any('risk governor KILLED' in r for r in rep['breakers'])


def test_open_positions_keep_their_exits_after_a_kill(tmp_path):
    market, t = world(after=16)
    eng, L = s5(tmp_path, NeutralProvider(), governor_at([150_000]))
    eng.run(market, t)
    nxt = market.dates[market.dates.get_loc(t) + 1]
    eng.run(market, nxt)
    assert [p.symbol for p in L.positions] == ['PB']
    eng.governor = governor_at([150_000, 130_000])
    eng.sentiment = FixedSentiment()
    k = market.dates.get_loc(nxt)
    for d in market.dates[k + 1:]:
        rep = eng.run(market, d)
        assert not rep['placed']
    assert not L.positions                                           # its stops and exits still ran
    assert all(call == ['PB'] for call in eng.sentiment.calls)       # only the holding, for its trail
    assert L.state['tighten_trails']                                 # a kill also tightens the trails
    done = L.closed_trades()
    assert done['symbol'].tolist() == ['PB'] and done['exit_reason'].iloc[0] == 'max hold 10 bars'


def test_vetoing_news_on_a_holding_tightens_its_trail(tmp_path):
    market, t = world()
    eng, L = s5(tmp_path, NeutralProvider())
    eng.run(market, t)
    nxt = market.dates[market.dates.get_loc(t) + 1]
    eng.run(market, nxt)
    pos = L.positions[0]
    assert eng._exits_for(pos) is eng.exits
    veto = SentimentReading('PB', 'x', 'ok', -0.6, 0.7, 5, True, 'fraud probe')
    eng.sentiment = FixedSentiment(PB=veto)
    rep = {}
    eng._conviction([], nxt, None, rep)                              # holdings are read every session
    assert pos.meta.get('tight', '').startswith('news veto') and rep['tightened'][0][0] == 'PB'
    assert eng._exits_for(pos) is eng.tight_exits


def test_a_crashing_sentiment_provider_is_treated_as_no_opinion(tmp_path):
    market, t = world()
    eng, L = s5(tmp_path, sentiment=Boom())
    rep = eng.run(market, t)
    assert [p[0] for p in rep['placed']] == ['PB'] and 'must not be called' in rep['sentiment_error']
    assert rep['conviction'] == [('PB', 'A+')]                       # the technical grade, unchanged


def test_the_s4b_path_ignores_sentiment_and_governor_tiers(tmp_path):
    """BotConfig() keeps swing_strategy 'reversion': the researched S4b path is untouched."""
    eng = SwingEngine(BotConfig(), PaperBroker(), Ledger(str(tmp_path), 'swing', 50_000), workdir=str(tmp_path),
                      log=lambda m: None, sentiment=Boom())
    assert not eng.pullback and eng.tight_exits is eng.exits


# ═════════════════════════════════════════════════════════════════════════════
# Momentum obeys a kill (buys stop, sales go on)
# ═════════════════════════════════════════════════════════════════════════════
def test_a_kill_leaves_momentum_buying_unless_it_opts_in(tmp_path):
    cfg = small_cfg()
    u, idx, dates = small_world()
    market = MomentumMarket(u, idx, cfg.momentum)

    def run_with(c, name):
        L = Ledger(str(tmp_path / name), 'momentum', 50_000)
        eng = MomentumEngine(c, PaperBroker(slippage_bps=0), L, workdir=str(tmp_path), log=lambda m: None,
                             governor=governor_at([150_000, 130_000]))
        return eng.run(market, dates[60])
    rep = run_with(cfg, 'default')                                     # default: kill halts swing only
    assert [p[0] for p in rep['placed']] == ['S0', 'S1'] and rep['governor']['regime'] == 'KILLED'
    opted = dataclasses.replace(cfg, governor=dataclasses.replace(cfg.governor, kill_halts=('swing', 'momentum')))
    rep = run_with(opted, 'opted')
    assert not rep['placed'] and any('risk governor KILLED' in r for r in rep['breakers'])


# ═════════════════════════════════════════════════════════════════════════════
# Shadow sleeve plumbing
# ═════════════════════════════════════════════════════════════════════════════
class FakeProvider:
    def __init__(self, *a, **k):
        pass

    def daily(self, symbols, lookback_days=400):
        rng = np.random.default_rng(1)
        out = {}
        for s in symbols:
            if s == '^NSEI':
                out[s] = daily_frame(20000 * np.exp(np.cumsum(np.full(320, 0.0006))), start='2025-07-01')
            else:
                out[s] = daily_frame(300 * np.exp(np.cumsum(rng.normal(0.001, 0.015, 320))), 400_000.0,
                                     start='2025-07-01')
        return out


def _shadow_plan(state):
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, 'sleeves.json'), 'w') as fh:
        json.dump({'swing': {'status': 'shadow', 'capital': 50000}, '_allocation': {'momentum': 0.67,
                                                                                     'swing': 0.33}}, fh)


def test_a_shadow_swing_run_writes_only_the_shadow_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(nsebot.data, 'YahooProvider', FakeProvider)
    monkeypatch.chdir(tmp_path)
    state = str(tmp_path / 'state')
    _shadow_plan(state)
    assert main(['swing', '--state', state]) == 0
    assert os.path.exists(os.path.join(state, 'shadow', 'swing', 'state.json'))
    assert not os.path.exists(os.path.join(state, 'swing', 'state.json'))


def test_a_shadow_sleeve_refuses_a_live_broker_and_a_real_ledger_with_positions(tmp_path, monkeypatch):
    monkeypatch.setattr(nsebot.data, 'YahooProvider', FakeProvider)
    monkeypatch.chdir(tmp_path)
    state = str(tmp_path / 'state')
    _shadow_plan(state)
    assert main(['swing', '--state', state, '--broker', 'kite']) == 4
    L = Ledger(state, 'swing', 50_000)
    L.state['pending'] = [{'spec': {'symbol': 'X', 'qty': 1}}]
    L.save()
    assert main(['swing', '--state', state]) == 4
    assert not os.path.exists(os.path.join(state, 'shadow', 'swing', 'state.json'))


def test_the_scheduler_gate_reads_the_shadow_ledger(tmp_path, monkeypatch):
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location('should_run', os.path.join(root, 'scripts', 'should_run.py'))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    (tmp_path / 'state' / 'shadow' / 'swing').mkdir(parents=True)
    (tmp_path / 'state' / 'shadow' / 'swing' / 'state.json').write_text(json.dumps({'last_processed': '2999-01-01'}))
    (tmp_path / 'state' / 'sleeves.json').write_text(json.dumps({'swing': {'status': 'shadow'}}))
    out = tmp_path / 'out'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_OUTPUT', str(out))
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'schedule')
    assert gate.main(['swing']) == 0
    assert out.read_text().startswith('run=false\nreason=session ')        # read the shadow ledger's last session
    assert gate.decide('swing', gate.datetime.now(gate.IST), {'positions': []}, plan={'status': 'shadow'})[0]
