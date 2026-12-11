"""Live glue between the RiskGovernor and the sleeves' ledgers.

One writer, many readers, so two workflows can never collide on its state:

  writer   the momentum run, the book's end-of-day mark. It computes the
           BOOK's equity (its own fresh mark plus the latest mark of every
           other real ledger under state/<mode>/ — shadow ledgers are
           notional and never count), feeds it to the governor, saves
           state/governor/state.json, and on a kill writes
           state/governor/KILL_REPORT.md and raises an alert.
  readers  the swing run (shadow or active): it reads the latest directive
           and never advances the governor. If swing runs before momentum
           on a given evening it acts on the previous session's directive —
           at most one session stale, and always on the safe side of a kill
           already recorded.

Ticker locks live here too: the momentum sleeve's held and pending symbols,
which the swing sleeve may not trade.
"""

import csv
import json
import logging
import os
import tempfile

import pandas as pd

from .risk.governor import KILLED, RiskGovernor
from .sleeves import REAL_SLEEVES

logger = logging.getLogger(__name__)
GOV_DIR = 'governor'


def gov_dir(root):
    return os.path.join(root, GOV_DIR)


def money_put_in(root, own_mode=None, own_initial=None):
    """The real book's starting capital: every real ledger's initial cash
    (₹50,000 x 3 = ₹1,50,000 for this repository's book). `own_initial` is
    the calling sleeve's, which may not be on disk yet on its first run.
    None if there is nothing to count."""
    total, seen = 0.0, False
    for mode in REAL_SLEEVES:
        if mode == own_mode and own_initial is not None:
            total, seen = total + float(own_initial), True
            continue
        path = os.path.join(root, mode, 'state.json')
        if os.path.exists(path):
            with open(path) as fh:
                total += float(json.load(fh).get('initial_cash') or 0.0)
            seen = True
    return total if seen and total > 0 else None


def load(root, cfg, own_mode=None, own_initial=None):
    """The governor from state/governor/state.json, or a fresh one whose
    levels are scaled to the money put in (exactly the configured ₹1,50,000 /
    ₹1,40,000 / ₹1,32,000 for this book)."""
    path = os.path.join(gov_dir(root), 'state.json')
    state = None
    if os.path.exists(path):
        with open(path) as fh:
            state = json.load(fh)
    baseline = None if state else money_put_in(root, own_mode, own_initial)
    return RiskGovernor(cfg, state, latch_dir=gov_dir(root), baseline=baseline)


def save(gov, root):
    d = gov_dir(root)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp_')
    try:
        with os.fdopen(fd, 'w') as fh:
            json.dump(gov.state(), fh, indent=1, default=str)
        os.replace(tmp, os.path.join(d, 'state.json'))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def latest_equity(root, mode):
    """A real ledger's most recent marked equity (0 when it has none)."""
    path = os.path.join(root, mode, 'equity.csv')
    if not os.path.exists(path):
        return 0.0
    last = None
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            last = row
    try:
        return float(last['equity']) if last else 0.0
    except (KeyError, TypeError, ValueError):
        return 0.0


def book_equity(root, own_mode, own_equity, skip=()):
    """The real book: this sleeve's fresh mark plus every other real
    ledger's latest mark. `skip` names sleeves whose cash this very run has
    already moved into `own_mode` (a retired sleeve being swept), so it is
    not counted twice."""
    others = sum(latest_equity(root, m) for m in REAL_SLEEVES if m != own_mode and m not in skip)
    return float(own_equity) + others


def held_elsewhere(root, mode='momentum'):
    """Symbols another sleeve holds or has queued to buy."""
    path = os.path.join(root, mode, 'state.json')
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        st = json.load(fh)
    held = {p['symbol'] for p in st.get('positions', [])}
    for p in st.get('pending', []):
        sym = p.get('symbol') or (p.get('spec') or {}).get('symbol')
        if sym and p.get('action', 'BUY') != 'SELL':
            held.add(sym)
    return held


def writer(root, cfg, own_mode='momentum', own_initial=None, skip=(), alert=None, positions_of=None, log=None):
    """Callback for the book's end-of-day run: (asof, sleeve_equity) -> directive."""
    log = log or logger.info

    def observe(asof, equity):
        gov = load(root, cfg, own_mode, own_initial)
        total = book_equity(root, own_mode, equity, skip)
        d = gov.observe(str(pd.Timestamp(asof).date()), total)
        save(gov, root)
        log(f'  governor: {d.regime} — book ₹{total:,.0f} ({d.reason})')
        if d.event:
            report = gov.report(positions_of() if positions_of else None)
            if d.event == 'killed':
                with open(os.path.join(gov_dir(root), 'KILL_REPORT.md'), 'w') as fh:
                    fh.write(report)
            if alert is not None:
                alert(f'nsebot RISK GOVERNOR — {d.event.upper()} at ₹{total:,.0f}', report)
        return d
    return observe


def reader(root, cfg):
    """Callback for every other sleeve: the stored directive, read-only."""
    def current(asof, equity):
        return load(root, cfg).directive()
    return current


def is_killed(root, cfg):
    return load(root, cfg).regime == KILLED
