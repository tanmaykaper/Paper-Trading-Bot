"""RiskGovernor: the ₹1,40,000 floor, the 3-cycle recovery window, the reset,
the ₹1,32,000 hard floor and the kill switch (nsebot/risk/governor.py), and
the live glue that feeds it the book's equity (nsebot/book_governor.py)."""

import json
import os

import pandas as pd
import pytest

from nsebot import book_governor
from nsebot.config import BotConfig, GovernorConfig
from nsebot.risk.governor import (FLOOR_CAPITAL, HARD_FLOOR_CAPITAL, INITIAL_CAPITAL, KILLED, NORMAL, RECOVERY,
                                  RiskGovernor, levels)

SESSIONS = [str(d.date()) for d in pd.bdate_range('2027-01-01', periods=120)]
WINDOW = 3 * 5                    # recovery_cycles x cycle_sessions


def run(gov, path, start=0):
    """Feed one equity per session; return the directives."""
    return [gov.observe(SESSIONS[start + i], eq) for i, eq in enumerate(path)]


# ── levels ─────────────────────────────────────────────────────────────────
def test_the_configured_levels_are_the_mandated_rupee_amounts():
    cfg = GovernorConfig()
    assert (INITIAL_CAPITAL, FLOOR_CAPITAL, HARD_FLOOR_CAPITAL) == (150_000, 140_000, 132_000)
    assert (cfg.initial_capital, cfg.floor_capital, cfg.hard_floor_capital) == (150_000, 140_000, 132_000)
    assert levels(cfg) == (150_000, 140_000, 132_000)
    assert levels(cfg, 150_000.0) == (150_000, 140_000, 132_000)
    assert levels(cfg, 75_000.0) == (75_000, 70_000, 66_000)      # same proportions for another book size


def test_the_config_refuses_inconsistent_levels():
    for bad in ({'floor_capital': 160_000}, {'hard_floor_capital': 141_000}, {'recovery_risk_mult': 1.5},
                {'recovery_risk_mult': 0.0}, {'recovery_cycles': 0}):
        with pytest.raises(ValueError):
            GovernorConfig(**bad)


# ── NORMAL ─────────────────────────────────────────────────────────────────
def test_normal_regime_at_or_above_the_floor_is_full_risk_and_any_valid_setup():
    gov = RiskGovernor()
    for d in run(gov, [150_000, 145_000, 140_000, 140_000.01]):
        assert (d.regime, d.entries_allowed, d.risk_mult, d.min_tier, d.tighten_trails) == (NORMAL, True, 1.0, 'B',
                                                                                             False)


# ── the ₹1.4L breach ───────────────────────────────────────────────────────
def test_a_breach_of_the_floor_enters_recovery_not_a_shutdown():
    gov = RiskGovernor()
    d = run(gov, [150_000, 139_999])[-1]
    assert d.regime == RECOVERY and d.event == 'entered recovery'
    assert d.entries_allowed                       # a minor dip is not a shutdown
    assert d.risk_mult == 0.5                      # per-trade risk cut by 50%
    assert d.min_tier == 'A+'                      # A+ setups only
    assert d.tighten_trails                        # tighter trailing stops
    assert d.sessions_left == WINDOW - 1           # the breach session uses window time


def test_recovery_mode_never_raises_risk_above_normal():
    gov = RiskGovernor()
    for d in run(gov, [150_000] + [139_000] * 10 + [141_000] + [138_000] * 3):
        assert 0.0 <= d.risk_mult <= 1.0
        if d.regime != NORMAL:
            assert d.risk_mult < 1.0


# ── the 3-cycle throttle and the kill ──────────────────────────────────────
def test_three_full_cycles_below_the_floor_trip_the_kill_switch():
    gov = RiskGovernor()
    ds = run(gov, [150_000] + [139_000] * WINDOW)
    for i, d in enumerate(ds[1:-1], start=1):      # sessions 1..14 below the floor: still trading at half risk
        assert d.regime == RECOVERY and d.entries_allowed and d.sessions_left == WINDOW - i
    assert [d.cycles_completed for d in ds[1:-1] if d.sessions_in_cycle == 0] == [1, 2]
    last = ds[-1]
    assert last.regime == KILLED and last.event == 'killed'
    assert not last.entries_allowed and last.risk_mult == 0.0
    assert 'after 3 recovery cycles' in last.reason


def test_the_kill_is_latched_even_if_equity_recovers():
    gov = RiskGovernor()
    run(gov, [150_000] + [139_000] * WINDOW)
    later = run(gov, [150_000, 160_000], start=WINDOW + 1)
    assert all(d.regime == KILLED and not d.entries_allowed for d in later)


def test_the_hard_floor_kills_at_once_from_normal_or_recovery():
    for path in ([150_000, 132_000], [150_000, 120_000], [150_000, 139_000, 135_000, 131_999]):
        d = run(RiskGovernor(), path)[-1]
        assert d.regime == KILLED and 'hard floor' in d.reason


def test_a_kill_halts_swing_only_by_default():
    cfg = GovernorConfig()
    assert cfg.kill_halts == ('swing',)
    d = run(RiskGovernor(cfg), [150_000, 130_000])[-1]
    assert d.halts('swing', cfg) and d.halts('momentum', cfg) is None
    assert RiskGovernor(cfg).observe(SESSIONS[0], 150_000).halts('swing', cfg) is None
    assert RiskGovernor(cfg).observe(SESSIONS[0], 139_000).halts('swing', cfg) is None      # recovery halts nothing


def test_momentum_can_opt_in_to_the_kill():
    cfg = GovernorConfig(kill_halts=('swing', 'momentum'))
    d = run(RiskGovernor(cfg), [150_000, 130_000])[-1]
    assert d.halts('swing', cfg) and d.halts('momentum', cfg)


# ── reset to NORMAL ────────────────────────────────────────────────────────
def test_recovering_above_the_floor_inside_the_window_resets_to_normal():
    gov = RiskGovernor()
    ds = run(gov, [150_000] + [139_000] * (WINDOW - 2) + [140_500])
    assert ds[-2].regime == RECOVERY and ds[-2].sessions_left == 2
    d = ds[-1]
    assert d.regime == NORMAL and d.event == 'recovered' and d.risk_mult == 1.0 and d.min_tier == 'B'
    # A later, separate breach gets a fresh full window.
    later = run(gov, [141_000] * 10 + [139_000], start=WINDOW)
    assert later[-1].regime == RECOVERY and later[-1].sessions_left == WINDOW - 1


def test_hovering_around_the_floor_cannot_buy_unlimited_windows():
    """A re-breach within 5 sessions of a reset resumes the old window."""
    gov = RiskGovernor()
    path = [150_000]
    for _ in range(6):                             # 4 sessions under, 1 at/over the floor, repeated
        path += [139_000] * 4 + [140_100]
    ds = run(gov, path)
    assert any(d.regime == KILLED for d in ds), 'the window ran out across the whipsaws'
    first_kill = next(i for i, d in enumerate(ds) if d.regime == KILLED)
    under = sum(1 for eq in path[:first_kill + 1] if eq < FLOOR_CAPITAL)
    assert under == WINDOW


# ── state handling ─────────────────────────────────────────────────────────
def test_state_round_trips_through_json_and_the_counters_continue():
    gov = RiskGovernor()
    run(gov, [150_000] + [139_000] * 7)
    again = RiskGovernor(GovernorConfig(), json.loads(json.dumps(gov.state())))
    assert again.directive() == gov.directive()
    ds = [again.observe(SESSIONS[8 + i], 139_000) for i in range(WINDOW - 7)]
    assert ds[-1].regime == KILLED and ds[-2].regime == RECOVERY


def test_a_rerun_of_the_same_session_replaces_its_mark_without_double_counting():
    gov = RiskGovernor()
    run(gov, [150_000, 139_000, 139_000])
    before = gov.directive()
    for eq in (139_000, 138_000, 139_500):
        d = gov.observe(SESSIONS[2], eq)
        assert (d.regime, d.sessions_left) == (before.regime, before.sessions_left)
    d = gov.observe(SESSIONS[2], 141_000)           # re-marked above the floor: that session recovered
    assert d.regime == NORMAL
    d = gov.observe(SESSIONS[2], 139_000)           # and back: same window, same count as before
    assert (d.regime, d.sessions_left) == (RECOVERY, before.sessions_left)


def test_a_kill_is_final_for_its_session_even_on_a_higher_re_mark():
    gov = RiskGovernor()
    run(gov, [150_000, 131_000])
    assert gov.observe(SESSIONS[1], 150_000).regime == KILLED


def test_sessions_out_of_order_and_nan_equity_are_errors():
    gov = RiskGovernor()
    run(gov, [150_000, 150_000])
    with pytest.raises(ValueError):
        gov.observe(SESSIONS[0], 150_000)
    with pytest.raises(ValueError):
        gov.observe(SESSIONS[3], float('nan'))


def test_the_kill_writes_a_latch_and_deleting_it_rebases_the_levels(tmp_path):
    gov = RiskGovernor(latch_dir=str(tmp_path))
    run(gov, [150_000, 131_000, 135_000])
    latch = tmp_path / 'GOVERNOR_KILLED'
    assert latch.exists() and gov.regime == KILLED
    latch.unlink()                                  # a human lifts it after reading the report
    d = gov.observe(SESSIONS[3], 135_000)
    assert d.regime == NORMAL and d.event == 'reset'
    assert (d.floor, d.hard_floor) == (126_000.0, 118_800.0)   # re-based: 140/150 and 132/150 of ₹1,35,000
    assert gov.state()['resets'][0]['equity'] == 135_000


def test_the_diagnostic_report_names_the_levels_positions_and_path():
    gov = RiskGovernor()
    run(gov, [150_000, 139_000, 131_000])
    text = gov.report({'momentum': [('ABC', 10, 100.0, 90.0)], 'swing': []})
    for needle in ('KILLED', '₹140,000', '₹132,000', 'ABC x10', 'swing: flat', '| 2027-01-04 |'):
        assert needle in text


# ── live glue ──────────────────────────────────────────────────────────────
def _ledger(root, mode, initial, eq_rows, positions=(), pending=()):
    d = os.path.join(root, mode)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'state.json'), 'w') as fh:
        json.dump({'initial_cash': initial, 'positions': [{'symbol': s} for s in positions],
                   'pending': list(pending)}, fh)
    with open(os.path.join(d, 'equity.csv'), 'w') as fh:
        fh.write('date,equity\n' + ''.join(f'{dt},{eq}\n' for dt, eq in eq_rows))


def test_the_book_is_every_real_ledger_and_never_a_shadow_one(tmp_path):
    root = str(tmp_path)
    _ledger(root, 'momentum', 50_000, [('2027-01-01', 99_000)], positions=['AAA'],
            pending=[{'spec': {'symbol': 'BBB'}, 'action': 'BUY'}, {'spec': {'symbol': 'CCC'}, 'action': 'SELL'}])
    _ledger(root, 'swing', 50_000, [('2027-01-01', 0)])
    _ledger(root, 'intraday', 50_000, [('2027-01-01', 0)])
    _ledger(os.path.join(root, 'shadow'), 'swing', 50_000, [('2027-01-01', 10)])
    assert book_governor.money_put_in(root) == 150_000
    assert book_governor.book_equity(root, 'momentum', 141_000) == 141_000
    assert book_governor.held_elsewhere(root) == {'AAA', 'BBB'}


def test_the_writer_persists_alerts_and_writes_the_kill_report(tmp_path):
    root = str(tmp_path)
    _ledger(root, 'swing', 50_000, [('2027-01-01', 0)])
    _ledger(root, 'intraday', 50_000, [('2027-01-01', 0)])
    alerts = []
    cfg = BotConfig().governor
    w = book_governor.writer(root, cfg, own_mode='momentum', own_initial=50_000,
                             alert=lambda subj, body: alerts.append(subj), log=lambda m: None)
    assert w(pd.Timestamp(SESSIONS[0]), 150_000).regime == NORMAL
    assert w(pd.Timestamp(SESSIONS[1]), 139_000).regime == RECOVERY
    assert book_governor.reader(root, cfg)(None, None).regime == RECOVERY     # readers see the stored directive
    assert w(pd.Timestamp(SESSIONS[2]), 131_000).regime == KILLED
    assert book_governor.is_killed(root, cfg)
    assert os.path.exists(os.path.join(root, 'governor', 'KILL_REPORT.md'))
    assert os.path.exists(os.path.join(root, 'governor', 'GOVERNOR_KILLED'))
    assert [a.split(' at ')[0] for a in alerts] == ['nsebot RISK GOVERNOR — ENTERED RECOVERY',
                                                    'nsebot RISK GOVERNOR — KILLED']


def test_a_small_test_book_gets_proportional_levels_not_the_absolute_ones(tmp_path):
    root = str(tmp_path)
    w = book_governor.writer(root, GovernorConfig(), own_mode='momentum', own_initial=100_000, log=lambda m: None)
    assert w(pd.Timestamp(SESSIONS[0]), 100_000).regime == NORMAL       # not killed below ₹1,32,000
    assert w(pd.Timestamp(SESSIONS[1]), 93_000).regime == RECOVERY     # below 140/150 of ₹1,00,000
