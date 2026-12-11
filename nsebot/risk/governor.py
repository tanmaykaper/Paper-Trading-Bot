"""RiskGovernor — book-level capital preservation around a fixed rupee floor.

Deterministic and standard-library only. It never sees a headline, a score
or a signal: it reads one number per session — the book's equity at the
close — and answers three questions for every sleeve: may it open new
positions, at what fraction of its normal risk, and at what minimum
conviction. Sentiment and signals may shape WHICH trade is taken; only this
module and the sizer decide HOW MUCH, and only this module decides WHETHER.

Regimes (levels from GovernorConfig, defaults below):

  NORMAL    equity >= ₹1,40,000 (FLOOR_CAPITAL)
            risk x1.0, any valid setup (tier B and up), normal trails.

  RECOVERY  equity < ₹1,40,000
            A dip below the floor is not a shutdown. The book gets a window
            of 3 completed cycles of 5 sessions (15 sessions, counting the
            breach session) to close back at or above the floor, trading
            at half risk (x0.5), A+ setups only, with tighter trails.
            Closing at or above the floor at any session resets to NORMAL.
            A re-breach within 5 sessions of that reset continues the old
            window rather than opening a fresh one, so equity that hovers
            around the floor cannot buy itself unlimited windows.

  KILLED    the window ran out with equity still below the floor, OR equity
            closed at or below ₹1,32,000 (HARD_FLOOR_CAPITAL, -12%) at any
            time. No new entries in the sleeves named in kill_halts (swing
            by default; momentum keeps its own 55% latch); open
            positions keep their stops and exits; a diagnostic report is
            produced and an alert raised. Latched: a later recovery does
            not lift it. A human lifts it by deleting the latch file, which
            re-bases the levels proportionally on that day's equity (the
            same convention as the drawdown latch in breakers.py).

Invariants (tests/test_governor.py):
  * risk_mult is 1.0 in NORMAL, recovery_risk_mult (< 1) in RECOVERY, 0 when
    KILLED — a drawdown can only cut risk, never raise it;
  * sessions must arrive in order; a repeat of the latest session is a
    re-mark that replaces that session's equity (counters do not advance
    twice); an earlier session is an error;
  * a kill is final for that session even if the same session is re-marked
    higher.
"""

import copy
import os
from dataclasses import asdict, dataclass

from ..config import GovernorConfig

INITIAL_CAPITAL = 150_000.0
FLOOR_CAPITAL = 140_000.0
HARD_FLOOR_CAPITAL = 132_000.0

NORMAL, RECOVERY, KILLED = 'NORMAL', 'RECOVERY', 'KILLED'
HISTORY_KEEP = 60


@dataclass(frozen=True)
class GovernorDirective:
    regime: str
    entries_allowed: bool
    risk_mult: float
    min_tier: str
    tighten_trails: bool
    equity: float
    floor: float
    hard_floor: float
    cycles_completed: int
    sessions_in_cycle: int
    sessions_left: int                       # in the recovery window; 0 outside it
    event: str = ''                          # 'entered recovery' | 'recovered' | 'killed' | 'reset' | ''
    reason: str = ''

    def halts(self, sleeve, cfg):
        """The reason `sleeve` may not open positions today, or None."""
        if self.regime == KILLED and sleeve in tuple(cfg.kill_halts):
            return f'risk governor KILLED: {self.reason}'
        return None

    def to_dict(self):
        return asdict(self)


def levels(cfg, baseline=None):
    """(baseline, floor, hard floor) in rupees. With no baseline, or one equal
    to cfg.initial_capital, the configured levels exactly (₹1,50,000 /
    ₹1,40,000 / ₹1,32,000); otherwise the same proportions of `baseline`
    (a different book size, or a human reset)."""
    if baseline is None or abs(float(baseline) - cfg.initial_capital) < 0.005:
        return float(cfg.initial_capital), float(cfg.floor_capital), float(cfg.hard_floor_capital)
    b = float(baseline)
    return (round(b, 2), round(b * cfg.floor_capital / cfg.initial_capital, 2),
            round(b * cfg.hard_floor_capital / cfg.initial_capital, 2))


def _fresh_state(cfg, baseline=None):
    base, floor, hard = levels(cfg, baseline)
    return {'regime': NORMAL, 'baseline': base, 'floor': floor,
            'hard_floor': hard, 'session': None, 'session_index': 0,
            'equity': None, 'cycles_completed': 0, 'sessions_in_cycle': 0,
            'recovery_started': None, 'last_recovered_index': None, 'killed_on': None,
            'kill_reason': None, 'event': '', 'history': [], 'resets': [], '_before': None}


class RiskGovernor:

    def __init__(self, cfg=None, state=None, latch_dir=None, baseline=None):
        """`baseline`: the money put in, for a FRESH governor (ignored once
        state exists). Defaults to cfg.initial_capital."""
        self.cfg = cfg or GovernorConfig()
        self.latch_dir = latch_dir               # None: in-memory latch only (backtests)
        self.s = _fresh_state(self.cfg, baseline)
        if state:
            self.s.update(copy.deepcopy(state))

    # ── the one input ───────────────────────────────────────────────────────
    def observe(self, session, equity):
        """Record the book's closing equity for `session` (a date or ISO
        string) and return the directive for decisions taken on that close."""
        session = str(session)[:10]
        equity = float(equity)
        if equity != equity:                     # NaN: refuse rather than guess
            raise ValueError('governor: equity is NaN')
        last = self.s['session']
        if last is not None and session < last:
            raise ValueError(f'governor: session {session} is before the last one seen ({last})')
        if last == session:
            killed_now = self.s['regime'] == KILLED and self.s['killed_on'] == session
            if killed_now or self.s.get('_before') is None:
                self.s['equity'] = equity        # a kill is final, even on a higher re-mark
                return self.directive()
            before = self.s['_before']           # re-mark: replay this session from its start
            self.s.update(copy.deepcopy(before))
            self.s['_before'] = before
        else:
            self.s['_before'] = {k: copy.deepcopy(v) for k, v in self.s.items() if k != '_before'}
        self.s['session_index'] = int(self.s['session_index']) + 1
        self.s['session'] = session
        self.s['equity'] = equity
        self.s['event'] = ''
        self._lift_latch_if_deleted(session, equity)
        self._step(session, equity)
        self._remember(session, equity)
        return self.directive()

    # ── transitions ─────────────────────────────────────────────────────────
    def _step(self, session, equity):
        s, c = self.s, self.cfg
        if s['regime'] == KILLED:
            return
        if equity <= s['hard_floor']:
            self._kill(session, f'equity ₹{equity:,.0f} at or below the hard floor ₹{s["hard_floor"]:,.0f}')
            return
        if s['regime'] == NORMAL:
            if equity >= s['floor']:
                return
            resume = (s['last_recovered_index'] is not None
                      and s['session_index'] - s['last_recovered_index'] <= c.whipsaw_sessions)
            if not resume:
                s['cycles_completed'], s['sessions_in_cycle'] = 0, 0
                s['recovery_started'] = session
            s['regime'] = RECOVERY
            s['event'] = 'entered recovery'
        elif equity >= s['floor']:               # RECOVERY, closed back at/above the floor
            s['regime'] = NORMAL
            s['last_recovered_index'] = s['session_index']
            s['event'] = 'recovered'
            return
        # RECOVERY and still under the floor: this session uses up window time.
        s['sessions_in_cycle'] = int(s['sessions_in_cycle']) + 1
        if s['sessions_in_cycle'] >= c.cycle_sessions:
            s['cycles_completed'] = int(s['cycles_completed']) + 1
            s['sessions_in_cycle'] = 0
        if s['cycles_completed'] >= c.recovery_cycles:
            self._kill(session, f'equity ₹{equity:,.0f} still below the ₹{s["floor"]:,.0f} floor after '
                                f'{c.recovery_cycles} recovery cycles ({c.recovery_cycles * c.cycle_sessions} '
                                f'sessions) since {s["recovery_started"]}')

    def _kill(self, session, reason):
        s = self.s
        s.update({'regime': KILLED, 'killed_on': session, 'kill_reason': reason, 'event': 'killed'})
        if self.latch_dir:
            os.makedirs(self.latch_dir, exist_ok=True)
            with open(self.latch_path, 'w') as fh:
                fh.write(f'{reason}\nKilled on {session}. Delete this file to lift the kill: the levels are '
                         f're-based on that day\'s equity.\n')

    def _lift_latch_if_deleted(self, session, equity):
        s, c = self.s, self.cfg
        if s['regime'] != KILLED or not self.latch_dir or os.path.exists(self.latch_path):
            return
        if s['killed_on'] == session:
            return                               # killed this very session: nothing to lift yet
        base, floor, hard = levels(c, equity)
        s['resets'].append({'session': session, 'equity': round(equity, 2), 'previous_kill': s['kill_reason']})
        s.update({'regime': NORMAL, 'baseline': base, 'floor': floor,
                  'hard_floor': hard, 'cycles_completed': 0, 'sessions_in_cycle': 0,
                  'recovery_started': None, 'last_recovered_index': None, 'killed_on': None,
                  'kill_reason': None, 'event': 'reset'})

    def _remember(self, session, equity):
        h = [r for r in self.s['history'] if r['session'] != session]
        h.append({'session': session, 'equity': round(equity, 2), 'regime': self.s['regime']})
        self.s['history'] = h[-HISTORY_KEEP:]

    # ── outputs ─────────────────────────────────────────────────────────────
    @property
    def latch_path(self):
        return os.path.join(self.latch_dir, self.cfg.latch_file) if self.latch_dir else None

    @property
    def regime(self):
        return self.s['regime']

    def directive(self):
        s, c = self.s, self.cfg
        regime = s['regime']
        eq = s['equity'] if s['equity'] is not None else s['baseline']
        window = c.recovery_cycles * c.cycle_sessions
        used = int(s['cycles_completed']) * c.cycle_sessions + int(s['sessions_in_cycle'])
        if regime == NORMAL:
            return GovernorDirective(NORMAL, True, 1.0, c.normal_min_tier, False, eq, s['floor'],
                                     s['hard_floor'], 0, 0, 0, s['event'],
                                     f'equity ₹{eq:,.0f} at or above the ₹{s["floor"]:,.0f} floor')
        if regime == RECOVERY:
            return GovernorDirective(RECOVERY, True, float(c.recovery_risk_mult), c.recovery_min_tier, True, eq,
                                     s['floor'], s['hard_floor'], int(s['cycles_completed']),
                                     int(s['sessions_in_cycle']), max(window - used, 0), s['event'],
                                     f'equity ₹{eq:,.0f} below the ₹{s["floor"]:,.0f} floor since '
                                     f'{s["recovery_started"]}: {max(window - used, 0)} session(s) left to recover')
        return GovernorDirective(KILLED, False, 0.0, c.recovery_min_tier, True, eq, s['floor'], s['hard_floor'],
                                 int(s['cycles_completed']), int(s['sessions_in_cycle']), 0, s['event'],
                                 s['kill_reason'] or 'killed')

    def state(self):
        """Plain, JSON-safe dict to persist and hand back to the constructor."""
        return copy.deepcopy(self.s)

    def report(self, sleeves=None):
        """Markdown diagnostic for a kill (or any time): levels, the window,
        the recent equity path and, if given, each sleeve's open positions
        as {sleeve: [(symbol, qty, entry, stop), ...]}."""
        s, d = self.s, self.directive()
        lines = ['# Risk governor diagnostic', '',
                 f'- **Regime:** {d.regime}' + (f' — {d.reason}' if d.reason else ''),
                 f'- **Session:** {s["session"]} · equity ₹{d.equity:,.0f}',
                 f'- **Levels:** baseline ₹{s["baseline"]:,.0f} · floor ₹{s["floor"]:,.0f} · '
                 f'hard floor ₹{s["hard_floor"]:,.0f}',
                 f'- **Recovery window:** {self.cfg.recovery_cycles} cycles x {self.cfg.cycle_sessions} sessions; '
                 f'used {d.cycles_completed} cycle(s) + {d.sessions_in_cycle} session(s); started '
                 f'{s["recovery_started"] or "—"}',
                 f'- **Kill:** {s["killed_on"] or "—"} · halts new entries in: {", ".join(self.cfg.kill_halts)}; '
                 f'exits and stops keep running', '']
        if sleeves:
            lines += ['## Open positions (managed by their own exits)', '']
            for name, rows in sleeves.items():
                lines.append(f'- {name}: ' + (', '.join(f'{r[0]} x{r[1]}' for r in rows) if rows else 'flat'))
            lines.append('')
        lines += ['## Recent sessions', '', '| session | equity | regime |', '|---|---|---|']
        lines += [f'| {r["session"]} | ₹{r["equity"]:,.0f} | {r["regime"]} |' for r in s['history'][-20:]]
        if s['resets']:
            lines += ['', '## Human resets', ''] + [f'- {r["session"]} at ₹{r["equity"]:,.0f} (was: '
                                                    f'{r["previous_kill"]})' for r in s['resets']]
        return '\n'.join(lines) + '\n'
