"""nsebot command line.

    python -m nsebot swing      [--broker paper|kite] [--state state]   end-of-day CNC cycle
    python -m nsebot intraday   [--broker paper|kite] [--state state]   MIS session loop to 15:10
    python -m nsebot momentum   [--state state]                         CNC momentum sleeve (paper)
    python -m nsebot backtest   [--out research_results]                full-engine portfolio backtest
    python -m nsebot status     [--state state]                         sleeves at a glance

Paper is the default broker. Kite needs KITE_API_KEY plus a daily token from
`python -m nsebot.kite_login`, and live order placement needs a static IP
(SEBI retail-algo rules) — see nsebot/broker/kite.py.

Exit codes: 0 ok · 2 Kite token missing/expired · 3 market data unusable.

Drawdown latches are written to state/<mode>/BREAKER_TRIPPED_<mode>, which the
workflows commit, so a latch survives GitHub Actions' fresh checkouts. Delete
that file (in the repo) to resume; the kill switch STOP_TRADING stays at the
repo root.
"""

import argparse
import logging
import os
import sys

import pandas as pd

from . import sleeves
from .broker.paper import PaperBroker
from .config import BotConfig
from .ledger import Ledger
from .notify import (EMAIL_OFF, email_configured, intraday_report, job_summary, momentum_report, send_email,
                     swing_report)

logger = logging.getLogger('nsebot')

MIN_RESOLVED = 0.70
JOB_BUDGET = pd.Timedelta(hours=5, minutes=40)   # GitHub stops a job at 6 h; leave room to save state


def _broker(kind):
    if kind == 'kite':
        from .broker.kite import KiteBroker, KiteSession
        return KiteBroker(KiteSession())
    return PaperBroker()


def _capital(mode):
    return float(os.environ.get(f'{mode.upper()}_CAPITAL', 50_000))


def _index(prov, lookback_days):
    """(the Nifty's daily bars or None, sessions put back into them): a day
    Yahoo left blank still counts when the big stocks traded on it."""
    from .data import fill_sessions
    from .universe import CALENDAR_STOCKS, INDEX_SYMBOL
    index = prov.daily([INDEX_SYMBOL], lookback_days=lookback_days).get(INDEX_SYMBOL)
    if index is None:
        return None, []
    index, lost = fill_sessions(index, prov.daily(list(CALENDAR_STOCKS), lookback_days=lookback_days))
    if lost:
        logger.info(f'no Nifty close on Yahoo for {[str(d.date()) for d in lost]}: counted as sessions, '
                    'the big stocks traded')
    return index, lost


def _lost_sessions_note(lost, last, asof):
    """One warning for the lost sessions this run is the first to pass."""
    new = [str(d.date()) for d in lost if d <= asof and (not last or d > pd.Timestamp(last))]
    return [f"Yahoo has no Nifty close for {', '.join(new)}: counted as a trading day because the big stocks "
            'traded'] if new else []


def _retired(mode, root='state'):
    """The reason this sleeve takes no new entries, or None while it opens
    positions (active with book capital, or shadow with notional capital)."""
    plan = sleeves.load(os.path.join(root, 'sleeves.json'))
    return None if sleeves.opens_positions(mode, plan) else sleeves.retired_note(mode, plan)


def _sweeps(root):
    """Retired sleeves that are flat and hand their cash to momentum: [(mode, ledger)]."""
    out = []
    for mode, plan in sleeves.load(os.path.join(root, 'sleeves.json')).items():
        if mode == 'momentum' or plan.get('status', 'active') != 'retired' or plan.get('sweep_to') != 'momentum':
            continue
        if not os.path.exists(os.path.join(root, mode, 'state.json')):
            continue
        L = Ledger(root, mode, _capital(mode))
        if not L.positions and not L.state.get('pending') and L.cash > 0.005:
            out.append((mode, L))
    return out


def _sentiment(cfg, ledger_dir):
    """The live provider, or a neutral one when switched off (config or
    NSEBOT_SENTIMENT=off). Either way the engine gets readings, never errors."""
    from .sentiment import NeutralProvider, NewsSentimentProvider
    if not cfg.sentiment.enabled or os.environ.get('NSEBOT_SENTIMENT', '').lower() in ('off', '0', 'false'):
        return NeutralProvider('disabled', 'sentiment switched off')
    return NewsSentimentProvider(cfg.sentiment, cache_path=os.path.join(ledger_dir, 'sentiment_cache.json'),
                                 log_path=os.path.join(ledger_dir, 'sentiment_log.csv'))


LEADER_REFETCH_WAIT_S = 60              # one patient second pass for symbols Yahoo throttled
LAST_CHANCE_IST = ('05:30', '09:15')     # the morning runs before the open: process even without the feed


def _last_chance(now=None):
    """Is this the last scheduled swing run before the next open (or a manual
    one)? Then the session is processed even when NSE's results feed failed,
    with no new earnings entries; earlier runs wait for a later one instead."""
    from .market import IST
    if os.environ.get('GITHUB_EVENT_NAME') == 'workflow_dispatch':
        return True
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=IST)
    now = now.tz_localize(IST) if now.tzinfo is None else now.tz_convert(IST)
    lo, hi = (pd.Timestamp(x).time() for x in LAST_CHANCE_IST)
    return lo <= now.time() < hi


def _leader_universe(prov, cfg, ledger, held, shared_lists=()):
    """L1 and E1 rank every liquid NSE stock, so they fetch the whole list
    (cached in the sleeve's own folder; when NSE refuses, the freshest saved
    copy, its own or one of `shared_lists`), with one second pass for what
    Yahoo throttled. Returns (universe, resolved share of the list, note)."""
    import time

    from .listing import nse_equities
    listed, note = nse_equities(os.path.join(ledger.dir, 'nse_equity_list.json'), cfg.momentum.series,
                                cfg.momentum.list_max_age_days, also=tuple(shared_lists))
    logger.info(f'NSE list: {note}')
    symbols = list(dict.fromkeys(listed + held))
    universe = prov.daily(symbols, lookback_days=420)
    missing = [s for s in symbols if s not in universe]
    if missing and len(missing) < len(symbols):
        logger.info(f'{len(missing)} symbols missing — one more pass in {LEADER_REFETCH_WAIT_S}s')
        time.sleep(LEADER_REFETCH_WAIT_S)
        universe.update(prov.daily(missing, lookback_days=420))
    resolved = sum(1 for s in listed if s in universe) / max(len(listed), 1)
    return universe, resolved, note


def cmd_swing(args):
    from . import book_governor
    from .config import SWING_STRATEGIES
    from .data import YahooProvider
    from .engine.market_view import DailyMarket, completed_session
    from .engine.swing import SwingEngine
    from .listing import ListUnavailable
    from .signals import EarningsSignalEngine, LeaderPullbackSignalEngine, PullbackSignalEngine
    from .universe import SWING_UNIVERSE

    plan = sleeves.load(os.path.join(args.state, 'sleeves.json'))
    strategy = (plan.get('swing') or {}).get('strategy', 'pullback')
    if strategy not in SWING_STRATEGIES:
        logger.error(f'unknown swing strategy {strategy!r} in sleeves.json (known: {sorted(SWING_STRATEGIES)})')
        return 4
    cfg = SWING_STRATEGIES[strategy]()
    shadow = sleeves.is_shadow('swing', plan)
    if shadow:
        # Rule: no live execution before the walk-forward gate and the shadow
        # record pass. A shadow sleeve is paper only, on notional capital.
        if args.broker != 'paper':
            logger.error('swing is in shadow (state/sleeves.json): paper broker only')
            return 4
        real = Ledger(args.state, 'swing', _capital('swing'))
        if real.positions or real.state.get('pending'):
            logger.error('swing is in shadow but its real ledger still holds positions: retire it and let '
                         'them exit before switching to shadow')
            return 4
    ledger = Ledger(sleeves.ledger_root(args.state, 'swing', plan), 'swing',
                    sleeves.capital('swing', plan, _capital('swing')))
    broker = _broker(args.broker)
    held = [p.symbol for p in ledger.positions] + [p['spec']['symbol'] for p in ledger.state['pending']]
    prov = YahooProvider()
    feed = None
    if strategy == 'earnings':
        from . import results_feed
        from .market import IST
        calendar, feed = results_feed.refresh(ledger.dir, pd.Timestamp.now(tz=IST).date())
        logger.info(f'results feed: {feed.detail}')
        if not feed.ok and not _last_chance():
            logger.warning('results feed incomplete — leaving this session to a later scheduled run')
            job_summary(f'### nsebot swing (earnings)\n\nResults feed incomplete ({feed.detail}); '
                        'the session waits for a later scheduled run. State untouched.\n')
            return 0
    if strategy in ('leader', 'earnings'):
        index, lost = _index(prov, 420)
        try:
            shared = [os.path.join(args.state, 'momentum', 'nse_equity_list.json')]    # refreshed by every momentum run
            universe, resolved, _ = (_leader_universe(prov, cfg, ledger, held, shared) if index is not None
                                     else ({}, 0.0, ''))
        except ListUnavailable as e:
            logger.error(f'no NSE equity list: {e}')
            send_email('nsebot swing — NO EQUITY LIST', f'{e}\n\nState left untouched.')
            return 3
        need, n_symbols = cfg.momentum.min_resolved, 'the NSE list'
        if strategy == 'leader':
            engine = LeaderPullbackSignalEngine(cfg.leader)
        else:                                       # no calendar when the feed failed: no new entries
            engine = EarningsSignalEngine(cfg.earnings, calendar=calendar if feed.ok else None)
    else:
        symbols = list(dict.fromkeys(SWING_UNIVERSE + held))
        universe = prov.daily(symbols, lookback_days=400)
        index, lost = _index(prov, 400)
        resolved, need, n_symbols = len(universe) / max(len(symbols), 1), MIN_RESOLVED, f'{len(symbols)} symbols'
        engine = PullbackSignalEngine(cfg.pullback)
    if index is None or resolved < need:
        msg = (f'market data unusable: index {"missing" if index is None else "ok"}, '
               f'{resolved:.0%} of {n_symbols} returned data (need {need:.0%}) — state left untouched')
        logger.error(msg)
        send_email('nsebot swing — DATA FAILURE', msg)
        return 3
    missing_held = sorted(set(held) - set(universe))
    if missing_held:
        logger.warning(f'no data for held/pending {missing_held} — their bars are processed next run')
    market = DailyMarket(universe, index, engine)
    asof = completed_session(index)
    if asof is None:
        logger.error('no completed session in the index data')
        return 3
    last = ledger.state.get('last_processed')
    rep = SwingEngine(cfg, broker, ledger, workdir='.', log=logger.info, latch_dir=ledger.dir,
                      retired=_retired('swing', args.state), sentiment=_sentiment(cfg, ledger.dir),
                      governor=book_governor.reader(args.state, cfg.governor),
                      exclude=lambda _asof: book_governor.held_elsewhere(args.state, 'momentum')).run(market, asof)
    rep['warnings'].extend(_lost_sessions_note(lost, last, asof))
    rep['shadow'] = shadow
    rep['strategy'] = strategy
    if feed is not None:
        rep['results_feed'] = feed.detail
        if not feed.ok:
            rep['warnings'].append(f'NSE results feed failed ({feed.detail}): no new earnings entries this session')
        elif feed.warning:
            rep['warnings'].append(feed.warning)
    md = swing_report(rep, ledger.contributed)
    print(md)
    job_summary(md)
    if rep.get('filled') or rep.get('closed') or rep.get('placed') or rep.get('breakers') or rep.get('warnings'):
        send_email(f"nsebot swing{' (shadow)' if shadow else ''} {rep['asof']} — "
                   f"equity ₹{rep.get('equity', 0):,.0f}", md)
    return 0


def cmd_intraday(args):
    from .data import YahooProvider
    from .engine.intraday import IntradayEngine

    cfg = BotConfig()
    ledger = Ledger(args.state, 'intraday', _capital('intraday'))
    engine = IntradayEngine(cfg, _broker(args.broker), ledger, workdir='.', log=logger.info,
                            latch_dir=ledger.dir, retired=_retired('intraday', args.state))
    reports = engine.run_session(YahooProvider(chunk_size=40, pause_s=0.5),
                                 deadline=pd.Timestamp.now(tz='Asia/Kolkata') + JOB_BUDGET)
    if not reports:
        # Started after the 15:10 square-off — a late or duplicate scheduled run
        # (docs/SCHEDULING.md). Nothing ran, so no report and no email.
        logger.info('intraday session already over when this run started — nothing to do')
        return 0
    md = intraday_report(reports, ledger)
    print(md)
    job_summary(md)
    send_email(f"nsebot intraday {ledger.state.get('session')}", md)
    return 0


def cmd_momentum(args):
    import pandas as pd

    from .data import YahooProvider
    from .engine.market_view import completed_session
    from .engine.momentum import MomentumEngine, MomentumMarket
    from .listing import ListUnavailable, nse_equities
    from . import book_governor

    cfg = BotConfig()
    m = cfg.momentum
    ledger = Ledger(args.state, 'momentum', _capital('momentum'))
    engine = MomentumEngine(cfg, PaperBroker(), ledger, workdir='.', log=logger.info, latch_dir=ledger.dir)
    prov = YahooProvider()
    index, lost = _index(prov, 420)
    asof = completed_session(index) if index is not None else None
    if asof is None:
        msg = 'market data unusable: no completed index session — state left untouched'
        logger.error(msg)
        send_email('nsebot momentum — DATA FAILURE', msg)
        return 3
    last = ledger.state.get('last_processed')
    processed = bool(last) and pd.Timestamp(last) >= asof
    due = not processed and engine.rebalance_due(MomentumMarket({}, index, m), asof)
    needed, note = engine.symbols_needed(), ''
    if due:
        try:
            listed, note = nse_equities(os.path.join(args.state, 'momentum', 'nse_equity_list.json'),
                                        m.series, m.list_max_age_days)
        except ListUnavailable as e:
            logger.error(f'no NSE equity list: {e}')
            send_email('nsebot momentum — NO EQUITY LIST', f'{e}\n\nRebalance skipped; state left untouched.')
            return 3
        universe = prov.daily(list(dict.fromkeys(listed + needed)), lookback_days=420)
        resolved = sum(1 for s in listed if s in universe) / max(len(listed), 1)
        if resolved < m.min_resolved:
            msg = (f'market data unusable: {resolved:.0%} of {len(listed)} listed symbols returned data '
                   f'(need {m.min_resolved:.0%}) — state left untouched')
            logger.error(msg)
            send_email('nsebot momentum — DATA FAILURE', msg)
            return 3
    else:
        universe = prov.daily(needed, lookback_days=30) if needed and not processed else {}
    missing = sorted(set(needed) - set(universe))
    if missing and not processed:
        logger.warning(f'no data for held/pending {missing} — they are valued at cost and filled next run')
    # Retired, flat sleeves hand their cash over in the same run that marks
    # this session, and their ledgers are written only once this one is safe.
    sweeps = [] if processed else _sweeps(args.state)
    received = [(mode, engine.receive(L.cash, mode, asof)) for mode, L in sweeps]
    # This run is the book's end-of-day mark, so it is the governor's one writer.
    engine.governor = book_governor.writer(
        args.state, cfg.governor, own_mode='momentum', own_initial=ledger.state['initial_cash'],
        skip=[mode for mode, _ in sweeps], alert=send_email,
        positions_of=lambda: {mode: [(p.symbol, p.qty) for p in Ledger(args.state, mode, 0).positions]
                              for mode in sleeves.REAL_SLEEVES})
    rep = engine.run(MomentumMarket(universe, index, m), asof)
    rep['warnings'].extend(_lost_sessions_note(lost, last, asof))
    for (mode, L), (_, amount) in zip(sweeps, received):
        L.move_cash(-amount, asof.date(), 'momentum')
        L.state.setdefault('breakers', {})['peak_equity'] = 0.0
        L.append_equity({'session': str(asof.date()), 'equity': round(L.cash, 2), 'cash': round(L.cash, 2),
                         'open_positions': 0, 'open_value': 0.0, 'realised_today': 0.0, 'peak_equity': 0.0,
                         'drawdown_pct': 0.0})
        L.save()
    rep['received'] = received
    rep['universe_note'] = note
    md = momentum_report(rep, ledger.contributed, ledger.closed_trades())
    print(md)
    job_summary(md)
    if any(rep.get(k) for k in ('filled', 'closed', 'placed', 'topups', 'selling', 'breakers', 'warnings',
                                'actions', 'received')):
        head = f"{rep['alert']} · " if rep.get('alert') else ''
        send_email(f"{head}nsebot momentum {rep['asof']} — equity ₹{rep.get('equity', 0):,.0f}", md)
    if rep.get('alert'):
        print(f"::warning::{rep['alert']}")                 # shown on the run's page even with email off
    return 0


def cmd_backtest(args):
    from .backtest import main as bt
    md = bt(args.out)
    print(md)
    job_summary(md)
    return 0


def cmd_status(args):
    from . import book_governor
    from .config import GovernorConfig
    plan = sleeves.load(os.path.join(args.state, 'sleeves.json'))
    rows = [(mode, args.state, mode) for mode in sleeves.REAL_SLEEVES]
    rows += [(f'{mode}*', sleeves.ledger_root(args.state, mode, plan), mode) for mode in plan
             if sleeves.is_shadow(mode, plan)]
    for label, root, mode in rows:
        L = Ledger(root, mode, sleeves.capital(mode, plan, _capital(mode)))
        t = L.closed_trades()
        net = float(t['net_pnl'].sum()) if len(t) else 0.0
        print(f"{label:9s} cash ₹{L.cash:,.0f} · open {len(L.positions)} · pending "
              f"{len(L.state.get('pending', []))} · closed {len(t)} (net ₹{net:+,.0f}) · "
              f"last session {L.state.get('last_processed') or L.state.get('session')}")
    gov = book_governor.load(args.state, GovernorConfig())
    d = gov.directive()
    if gov.state()['session'] is None:
        print(f"governor  no mark yet (the next momentum run makes the first) · floor ₹{d.floor:,.0f} · "
              f"hard ₹{d.hard_floor:,.0f}")
    else:
        print(f"governor  {d.regime} on {gov.state()['session']} · book ₹{d.equity:,.0f} · floor ₹{d.floor:,.0f}"
              f" · hard ₹{d.hard_floor:,.0f} · {d.reason}")
    if any(sleeves.is_shadow(m, plan) for m in plan):
        print('* shadow: notional capital, not part of the book')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='nsebot')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('swing', 'intraday'):
        p = sub.add_parser(name)
        p.add_argument('--broker', choices=['paper', 'kite'], default=os.environ.get('NSEBOT_BROKER', 'paper'))
        p.add_argument('--state', default='state')
    p = sub.add_parser('momentum')            # paper only: see nsebot/engine/momentum.py
    p.add_argument('--state', default='state')
    p = sub.add_parser('backtest')
    p.add_argument('--out', default='research_results')
    p = sub.add_parser('status')
    p.add_argument('--state', default='state')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        stream=sys.stdout)
    if args.cmd in ('swing', 'intraday', 'momentum') and not email_configured():
        logger.warning(EMAIL_OFF)
        job_summary(f'> ⚠️ {EMAIL_OFF}\n')
    try:
        return {'swing': cmd_swing, 'intraday': cmd_intraday, 'momentum': cmd_momentum,
                'backtest': cmd_backtest, 'status': cmd_status}[args.cmd](args)
    except Exception as e:
        if type(e).__name__ == 'TokenExpired':
            logger.error(f'Kite token problem: {e}')
            send_email('nsebot — KITE TOKEN EXPIRED', f'{e}\n\nNew entries halted. Exchange-side stops '
                                                        f'(GTT / SL-M) remain in force.')
            return 2
        raise


if __name__ == '__main__':
    sys.exit(main())
