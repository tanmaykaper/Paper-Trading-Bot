"""Which sleeves trade, with what: state/sleeves.json, edited by hand.

    {"momentum": {"status": "active"},
     "swing":    {"status": "shadow", "capital": 50000, ...},
     "_allocation": {"momentum": 0.6667, "swing": 0.3333}}

  active    trades as designed with real (paper-book) capital in
            state/<mode>/ (also the default for a sleeve not listed)
  shadow    runs its engine end to end — signals, sentiment, conviction,
            sizing, exits, governor — on a separate NOTIONAL ledger in
            state/shadow/<mode>/ with `capital` rupees that are not part of
            the book and never move. Paper broker only. The dry-run stage a
            sleeve passes through before any capital moves to it.
  retired   takes no new entries; open positions still run to their exits.
            Once flat, the sleeve named in `sweep_to` takes its cash on that
            sleeve's next run, and the schedule gate stops running it.

`_allocation` is the target split of the real book between sleeves once a
shadow sleeve is promoted. Nothing moves money automatically: promotion is
a human edit (status -> active) plus a recorded transfer, after the
walk-forward gate and the shadow record both pass (docs/SWING_REVIVAL.md).

Standard library only: the schedule gate (scripts/should_run.py) and the
README chart (scripts/progress.py) read it before anything is installed.
"""

import json
import os

PATH = os.path.join('state', 'sleeves.json')
REAL_SLEEVES = ('swing', 'intraday', 'momentum')     # ledgers under state/<mode>/: the real paper book
SHADOW_DIR = 'shadow'


def load(path=PATH):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        plan = json.load(fh)
    return {k: v for k, v in plan.items() if isinstance(v, dict) and not k.startswith('_')}


def plan_for(mode, plan=None):
    return (plan if plan is not None else load()).get(mode, {'status': 'active'})


def status(mode, plan=None):
    s = plan_for(mode, plan).get('status', 'active')
    if s not in ('active', 'shadow', 'retired'):
        raise ValueError(f'unknown sleeve status {s!r} for {mode} in state/sleeves.json')
    return s


def is_active(mode, plan=None):
    """Trades real (paper-book) capital."""
    return status(mode, plan) == 'active'


def is_shadow(mode, plan=None):
    return status(mode, plan) == 'shadow'


def opens_positions(mode, plan=None):
    """Runs its entries: active with book capital, or shadow with notional capital."""
    return status(mode, plan) in ('active', 'shadow')


def ledger_root(root, mode, plan=None):
    """Where this sleeve's ledger lives: state/ for the book, state/shadow/ for a shadow test."""
    return os.path.join(root, SHADOW_DIR) if is_shadow(mode, plan) else root


def capital(mode, plan=None, default=50_000.0):
    """Starting capital of a fresh ledger: the plan's `capital` if given."""
    try:
        return float(plan_for(mode, plan).get('capital', default))
    except (TypeError, ValueError):
        return float(default)


def allocation(path=PATH):
    """Target share of the real book per sleeve, from `_allocation` (sums to 1)."""
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        raw = json.load(fh).get('_allocation') or {}
    alloc = {k: float(v) for k, v in raw.items()}
    if alloc and abs(sum(alloc.values()) - 1.0) > 1e-3:
        raise ValueError(f'_allocation in {path} must sum to 1, got {sum(alloc.values()):.4f}')
    return alloc


def retired_note(mode, plan=None):
    p = plan_for(mode, plan)
    since = f" since {p['since']}" if p.get('since') else ''
    return f'sleeve retired{since} (state/sleeves.json): no new entries, exits still run'
