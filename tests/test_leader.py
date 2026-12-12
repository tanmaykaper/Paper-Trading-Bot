"""L1, the leader pullback: the live signal must be the lab's selected rule,
bar for bar; the engine must rank, cap and exit as tested; and a split
during a 30-session hold must not read as a stop-out."""

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

import nsebot.data
import nsebot.listing
from nsebot.__main__ import main
from nsebot.broker.base import OrderSpec
from nsebot.broker.paper import PaperBroker
from nsebot.config import (MAX_RISK_PCT, SWING_STRATEGIES, LeaderSignalConfig, swing_leader_config,
                           swing_pullback_config)
from nsebot.engine import DailyMarket, SwingEngine
from nsebot.engine import swing as swing_module
from nsebot.ledger import Ledger
from nsebot.research import swing_lab as lab
from nsebot.research.diagnosis import adjusted, ca_events
from nsebot.research.experiments import Panel
from nsebot.risk.conviction import technical_grade
from nsebot.risk.exits import Position, evaluate
from nsebot.sentiment import NeutralProvider
from nsebot.signals import LeaderPullbackSignalEngine, Signal
from conftest import daily_frame


def universe(n=40, days=620, seed=11):
    """Mixed drifts so leaders exist; some names too cheap or too thin to be
    eligible; a few listed late."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2020-01-01', periods=days)
    out = {}
    for k in range(n):
        drift = 0.0012 * ((k % 7) - 2) / 3
        r = rng.normal(drift, 0.02, days) + 0.01 * np.sin(np.arange(days) / (6 + k % 5))
        c = (30 if k % 13 == 5 else 150) * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.006, days))
        u = np.abs(rng.normal(0, 0.012, days))
        v = (1e5 if k % 11 == 3 else 1e6) * (1 + rng.random(days))
        df = pd.DataFrame({'datetime': dates, 'open': o, 'high': np.maximum(o, c) * (1 + u),
                           'low': np.minimum(o, c) * (1 - u), 'close': c, 'volume': v})
        out[f'S{k:02d}'] = df.iloc[90:].reset_index(drop=True) if k % 9 == 4 else df
    index = daily_frame(20000 * np.exp(np.cumsum(np.full(days, 0.0004))), start='2020-01-01')
    return out, index


# ═════════════════════════════════════════════════════════════════════════════
# The signal is the lab's rule
# ═════════════════════════════════════════════════════════════════════════════
def test_the_live_signal_is_the_lab_rule_on_every_bar():
    frames, index = universe()
    P = Panel(frames)
    F = lab.Lab(P, adjusted(P, ca_events(P)))
    sig, stop, order = lab.signals(F, lab.Spec('LPB'))
    want = sig & F.gate[:, None]

    cfg = LeaderSignalConfig(min_scored=1)
    m = DailyMarket(frames, index, LeaderPullbackSignalEngine(cfg))
    got = np.zeros_like(want)
    got_stop = np.full(want.shape, np.nan)
    col = {s: j for j, s in enumerate(P.symbols)}
    row = {d: i for i, d in enumerate(P.dates)}
    for s, f in m.feats.items():
        for d, ok, st in zip(f.index, f['signal'].to_numpy(), f['stop'].to_numpy()):
            got[row[d], col[s]] = ok
            got_stop[row[d], col[s]] = st
    assert want.sum() >= 40                                   # the comparison has teeth
    assert (got == want).all()
    assert np.allclose(got_stop[want], stop[want])
    # ...and the momentum ranking is the lab's order
    t = int(np.argmax(want.sum(axis=1)))
    live = [s.symbol for s in m.signals(P.dates[t])]
    lab_order = [P.symbols[j] for j in np.argsort(-order[t]) if want[t, j]]
    assert live == lab_order


def test_illiquid_and_cheap_names_are_neither_ranked_nor_signalled():
    frames, index = universe()
    m = DailyMarket(frames, index, LeaderPullbackSignalEngine(LeaderSignalConfig(min_scored=1)))
    out = 0
    for f in m.feats.values():
        off = ~f['liquid'].astype(bool)
        out += int(off.sum())
        assert f.loc[off, 'leader_pct'].isna().all() and not f.loc[off, 'signal'].any()
    assert m.feats['S03'].loc['2021':, 'liquid'].eq(False).all()        # thin all along (k % 11 == 3)
    assert out > 2000


def test_no_signal_while_the_market_is_under_its_average_or_data_is_thin():
    frames, index = universe()
    m = DailyMarket(frames, index, LeaderPullbackSignalEngine(LeaderSignalConfig(min_scored=1)))
    for f in m.feats.values():
        assert not (f['signal'] & ~f['market_ok']).any()
    shut = DailyMarket(frames, index, LeaderPullbackSignalEngine(LeaderSignalConfig(min_scored=10_000)))
    assert not any(f['signal'].any() for f in shut.feats.values())


def test_the_features_use_no_future_bars():
    frames, index = universe()
    eng = LeaderPullbackSignalEngine(LeaderSignalConfig(min_scored=1))
    full = DailyMarket(frames, index, eng)
    cut = pd.Timestamp(full.dates[450])
    part = DailyMarket({s: d[d['datetime'] <= cut] for s, d in frames.items()},
                       index[index['datetime'] <= cut], eng)
    for s, f in part.feats.items():
        a, b = f.loc[:cut, ['signal', 'leader_pct', 'market_ok', 'stop']], full.feats[s].loc[:cut, ['signal', 'leader_pct', 'market_ok', 'stop']]
        pd.testing.assert_frame_equal(a, b)


def test_quality_points_for_the_leader_tier():
    def sig(**f):
        return Signal('X', 'swing', 'LONG', 'leader_pullback', pd.Timestamp('2027-01-01'), 100, 95, 2, 0.5, f)
    assert technical_grade(sig(trend_aligned=True, top_leader=True, strong_close=True))[0] == 'A+'
    assert technical_grade(sig(trend_aligned=True, top_leader=True, strong_volume=True))[0] == 'A'
    assert technical_grade(sig(strong_volume=True))[0] == 'B'          # S5's points do not count for L1


# ═════════════════════════════════════════════════════════════════════════════
# Config: the selected exits, and the risk rules unchanged
# ═════════════════════════════════════════════════════════════════════════════
def _pos(entry=100.0, stop=95.0):
    return Position('X', 'swing', 'LONG', 10, entry, stop, stop, pd.Timestamp('2027-01-01'), 2.0)


def test_l1_holds_to_its_stop_or_thirty_sessions_with_no_trail():
    cfg = swing_leader_config()
    p = _pos()
    big = {'open': 120, 'high': 125, 'low': 119, 'close': 124, 'datetime': pd.Timestamp('2027-01-05')}
    assert evaluate(p, big, cfg.swing_exits, atr=2.0).action == 'HOLD'          # +5R: no trail, no target
    p.bars_held = 29
    assert evaluate(p, big, cfg.swing_exits).reason == 'max hold 30 bars'
    tight = evaluate(_pos(), big, cfg.swing_tight_exits, atr=2.0)
    assert tight.action == 'TRAIL' and tight.new_stop > 100.0                    # recovery: a profit lock


def test_l1_keeps_the_risk_rules():
    cfg = swing_leader_config()
    z = cfg.swing_sizing
    assert z.sizing_mode == 'fixed_risk' and z.base_risk_pct == 0.010 and z.risk_cap_pct == MAX_RISK_PCT
    assert z.max_positions == 5 and z.max_portfolio_heat_pct == 0.05 and z.max_cost_r == 0.15
    assert cfg.swing_breakers.max_consecutive_losses == 3 and cfg.swing_breakers.resume_size_mult == 0.5
    assert cfg.governor.recovery_min_tier == 'A+'
    assert set(SWING_STRATEGIES) == {'pullback', 'leader', 'earnings'}


# ═════════════════════════════════════════════════════════════════════════════
# Engine: ranking, entry count, sectors
# ═════════════════════════════════════════════════════════════════════════════
class StubMarket:
    """Just enough market for entry decisions: fixed signals, a weak tape."""

    def __init__(self, sigs, asof):
        self.sigs, self.dates = sigs, pd.DatetimeIndex([asof])

    def signals(self, asof):
        return [dataclasses.replace(s, features=dict(s.features)) for s in self.sigs]

    def bars_after(self, *a):
        return pd.DataFrame()

    def last_close(self, *a):
        return None

    def bar(self, *a):
        return None

    def regime_at(self, asof):
        return {'score': 0.2, 'size_mult': 0.5, 'max_new_entries': 1, 'breadth': 0.3}

    def turnover(self, symbol, asof):
        return 5e8


def candidates(asof, symbols=('LOW', 'HIGH', 'APLUS')):
    plain = {'trend_aligned': True, 'top_leader': False, 'strong_close': False}
    best = {'trend_aligned': True, 'top_leader': True, 'strong_close': True}
    spec = {'LOW': (0.5, plain), 'HIGH': (0.9, plain), 'APLUS': (0.3, best)}
    return [Signal(s, 'swing', 'LONG', 'leader_pullback', asof, 500.0, 470.0, 12.0, spec.get(s, (0.4, plain))[0],
                   spec.get(s, (0.4, plain))[1]) for s in symbols]


def engine(cfg, root):
    L = Ledger(str(root), 'swing', 50_000.0)
    return SwingEngine(cfg, PaperBroker(slippage_bps=5), L, workdir=str(root), log=lambda m: None,
                       sentiment=NeutralProvider()), L


def test_l1_ranks_by_momentum_and_fills_free_slots_in_a_weak_tape(tmp_path):
    asof = pd.Timestamp('2027-03-01')
    eng, _ = engine(swing_leader_config(), tmp_path / 'l1')
    rep = eng.run(StubMarket(candidates(asof), asof), asof)
    assert [p[0] for p in rep['placed']] == ['HIGH', 'LOW', 'APLUS']           # momentum order, no dial cap
    s5, _ = engine(swing_pullback_config(), tmp_path / 's5')
    rep = s5.run(StubMarket(candidates(asof), asof), asof)
    assert [p[0] for p in rep['placed']] == ['APLUS']                           # S5: tier first, dial caps at 1


def test_unmapped_names_are_their_own_sector_but_mapped_ones_stay_capped(tmp_path, monkeypatch):
    asof = pd.Timestamp('2027-03-01')
    monkeypatch.setattr(swing_module, 'SECTOR_MAP', {'BANK1': 'BANKS', 'BANK2': 'BANKS', 'BANK3': 'BANKS'})
    sigs = candidates(asof, ('U1', 'U2', 'U3', 'BANK1', 'BANK2', 'BANK3'))
    eng, _ = engine(swing_leader_config(), tmp_path)
    rep = eng.run(StubMarket(sigs, asof), asof)
    placed = [p[0] for p in rep['placed']]
    assert set(placed) >= {'U1', 'U2', 'U3'} and len([s for s in placed if s.startswith('BANK')]) == 2


# ═════════════════════════════════════════════════════════════════════════════
# Splits and bonuses during a hold
# ═════════════════════════════════════════════════════════════════════════════
def held_world(tmp_path):
    """A position filled at ~₹1,000 on day 1 with a stop at ₹940."""
    closes = np.r_[np.full(30, 1000.0), np.full(10, 1010.0)]
    df = daily_frame(closes, 400_000.0, start='2027-01-01')
    index = daily_frame(np.full(len(df), 20000.0), start='2027-01-01')
    cfg = swing_leader_config()
    eng, L = engine(cfg, tmp_path)
    signal_day = df['datetime'].iloc[29]
    spec = OrderSpec('SPL', 'LONG', 20, 'CNC', 1000.0, 940.0, str(signal_day), meta={'atr': 20.0})
    L.state['pending'] = [{'spec': spec.to_dict(), 'order_id': 'x', 'placed': str(signal_day)}]
    L.save()
    fill_day = df['datetime'].iloc[30]
    eng.run(DailyMarket({'SPL': df}, index, LeaderPullbackSignalEngine()), fill_day)
    assert [p.symbol for p in L.positions] == ['SPL'] and L.positions[0].qty == 20
    return df, index, eng, L


def test_a_split_the_data_has_adjusted_rescales_the_position_instead_of_stopping_it(tmp_path):
    df, index, eng, L = held_world(tmp_path)
    cost = L.positions[0].qty * L.positions[0].entry_price
    after = df.copy()
    for k in ('open', 'high', 'low', 'close'):                  # 1:1 bonus, history adjusted by the source
        after[k] = after[k] / 2.0
    day = after['datetime'].iloc[33]
    rep = eng.run(DailyMarket({'SPL': after}, index, LeaderPullbackSignalEngine()), day)
    p = L.positions[0]
    assert p.qty == 40 and p.stop == pytest.approx(470.0) and p.initial_stop == pytest.approx(470.0)
    assert p.qty * p.entry_price == pytest.approx(cost)
    assert not rep['closed'] and any('split/bonus 2:1' in w for w in rep['warnings'])
    assert rep['equity'] == pytest.approx(L.cash + 40 * 505.0, rel=1e-6)


def test_an_unadjusted_gap_waits_for_the_data_then_is_processed_as_priced(tmp_path):
    df, index, eng, L = held_world(tmp_path)
    raw = df.copy()
    for k in ('open', 'high', 'low', 'close'):                  # bonus day 32; the source has NOT adjusted
        raw.loc[32:, k] = raw.loc[32:, k] / 2.0
    mkt = DailyMarket({'SPL': raw}, index, LeaderPullbackSignalEngine())
    for i in (32, 33, 34):
        rep = eng.run(mkt, raw['datetime'].iloc[i])
        assert not rep['closed'] and [p.symbol for p in L.positions] == ['SPL']
        assert any('not adjusted' in w for w in rep['warnings'])
    rep = eng.run(mkt, raw['datetime'].iloc[35])
    assert rep['closed'] and rep['closed'][0][1] == 'stop (gap)'
    assert any('processed as priced' in w for w in rep['warnings'])


def test_an_unadjusted_gap_the_data_then_adjusts_is_rescaled_and_kept(tmp_path):
    df, index, eng, L = held_world(tmp_path)
    raw = df.copy()
    for k in ('open', 'high', 'low', 'close'):
        raw.loc[32:, k] = raw.loc[32:, k] / 2.0
    rep = eng.run(DailyMarket({'SPL': raw}, index, LeaderPullbackSignalEngine()), raw['datetime'].iloc[32])
    assert not rep['closed']
    fixed = df.copy()
    for k in ('open', 'high', 'low', 'close'):
        fixed[k] = fixed[k] / 2.0
    rep = eng.run(DailyMarket({'SPL': fixed}, index, LeaderPullbackSignalEngine()), fixed['datetime'].iloc[33])
    p = L.positions[0]
    assert not rep['closed'] and p.qty == 40 and 'ca_suspect' not in p.meta


# ═════════════════════════════════════════════════════════════════════════════
# The daily command
# ═════════════════════════════════════════════════════════════════════════════
class WideProvider:
    def __init__(self, *a, **k):
        pass

    def daily(self, symbols, lookback_days=400):
        frames, index = universe(n=40, days=480, seed=3)
        out = {s: frames[s] for s in symbols if s in frames}
        if '^NSEI' in symbols:
            out['^NSEI'] = index
        return out


def test_the_swing_command_runs_l1_over_the_whole_list(tmp_path, monkeypatch):
    monkeypatch.setattr(nsebot.data, 'YahooProvider', WideProvider)
    monkeypatch.setattr(nsebot.listing, 'nse_equities',
                        lambda *a, **k: ([f'S{k:02d}' for k in range(40)], 'test list'))
    monkeypatch.setitem(SWING_STRATEGIES, 'leader',
                        lambda: dataclasses.replace(swing_leader_config(), leader=LeaderSignalConfig(min_scored=10)))
    seen = []
    real = SwingEngine.run
    monkeypatch.setattr(SwingEngine, 'run', lambda self, m, a: seen.append((self.strategy, type(m.engine).__name__,
                                                                             len(m.feats))) or real(self, m, a))
    monkeypatch.chdir(tmp_path)
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'sleeves.json').write_text(json.dumps({'swing': {'status': 'shadow', 'capital': 50000,
                                                              'strategy': 'leader'}}))
    assert main(['swing', '--state', str(state)]) == 0
    st = json.loads((state / 'shadow' / 'swing' / 'state.json').read_text())
    assert st['last_processed']
    assert seen == [('leader', 'LeaderPullbackSignalEngine', 40)]
    assert not os.path.exists(state / 'swing' / 'state.json')


def test_an_unknown_strategy_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(nsebot.data, 'YahooProvider', WideProvider)
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'sleeves.json').write_text(json.dumps({'swing': {'status': 'shadow', 'strategy': 'yolo'}}))
    assert main(['swing', '--state', str(state)]) == 4
