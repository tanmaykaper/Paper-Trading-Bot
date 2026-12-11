"""Swing (CNC) end-of-day cycle.

One call per session, after the close:

  1 FILL      yesterday's plans at the open of the first bar after their
              signal (paper), or reconcile the real AMO fill (Kite). An open
              already through the stop cancels the plan — the research rule.
  2 EXITS     every bar each position has not yet seen, oldest first: stop
              (gap-aware) > EMA-5 reversion target > 7-session time stop.
              Catching up bar-by-bar means a missed run never skips a stop.
  3 BREAKERS  mark equity, check loss streak / daily loss / drawdown / kill file.
  4 ENTRIES   today's dip signals -> half-Kelly sizing under the cap stack ->
              plans that fill at tomorrow's open. A run of sessions where
              signals arrive, slots are free and sizing still opens nothing
              raises a warning: that is how V2 died, and round 5 found the
              same shape in this engine (docs/RESEARCH.md).
  5 PERSIST   state.json, trades.csv, equity.csv — committed by the workflow.

Idempotent: a session that has already been processed is skipped, so a
re-run (or a GitHub Actions retry) cannot double-fill or double-exit.

With cfg.swing_strategy == 'pullback' (S5, Dec 2026) step 4 adds, in order:
  ticker locks   a symbol the momentum sleeve holds or is buying is skipped
                 (momentum has priority; the two never trade the same name)
  sentiment      one SentimentReading per candidate and per holding, from an
                 injected provider; failures are neutral readings
  conviction     technical grade +/- one notch of sentiment, veto = skip
                 (risk/conviction.py), filtered at the governor's minimum
                 tier and ranked tier first, then depth of the pullback
  governor       an injected callback returns the RiskGovernor's directive
                 for today's close: halts entries when KILLED, scales risk
                 (x1 / x0.5), sets the minimum tier, and switches every
                 open position to tighter trails from the next bar
A held name with vetoing news also trails tighter from the next bar. S4b
('reversion') ignores all of this and runs exactly as researched.
"""

import logging

import pandas as pd

from ..broker.base import OrderSpec
from ..config import tightened
from ..market import TickTable, round_stop
from ..risk import BreakerVerdict, CircuitBreakers, allocate, estimate_edge, evaluate
from ..risk.conviction import grade, meets
from ..risk.exits import advance
from ..universe import sector_of
from .book import Book

logger = logging.getLogger(__name__)

PENDING_EXPIRY_SESSIONS = 3
STARVED_ALERT_SESSIONS = 3          # signals + free slots + nothing opened, this many sessions running


class SwingEngine:
    mode = 'swing'

    def __init__(self, cfg, broker, ledger, workdir='.', log=None, latch_dir=None, retired=None,
                 sentiment=None, governor=None, exclude=None):
        self.cfg = cfg
        self.retired = retired                      # a reason: no new entries, exits still run
        self.sizing, self.exits = cfg.swing_sizing, cfg.swing_exits
        self.pullback = getattr(cfg, 'swing_strategy', 'reversion') == 'pullback'
        self.tight_exits = tightened(self.exits) if self.pullback else self.exits
        self.sentiment = sentiment                  # .read(symbols, session) -> {symbol: SentimentReading}
        self.governor = governor                    # (asof, sleeve_equity) -> GovernorDirective
        self.exclude = exclude                      # asof -> symbols another sleeve holds or is buying
        self.broker, self.L = broker, ledger
        self.breakers = CircuitBreakers(cfg.swing_breakers, self.mode,
                                        state=ledger.state.get('breakers'), workdir=workdir,
                                        latch_dir=latch_dir)
        self.log = log or logger.info
        self.book = Book(ledger, broker, self.breakers, self.mode, self.sizing.leverage, self.log)
        self.ticks = getattr(broker, 'ticks', None) or TickTable()

    def run(self, market, asof=None):
        L, st = self.L, self.L.state
        asof = pd.Timestamp(asof if asof is not None else market.dates[-1])
        report = {'mode': self.mode, 'asof': str(asof.date()), 'filled': [], 'cancelled': [],
                  'closed': [], 'placed': [], 'declined': [], 'status': 'ok'}
        if st.get('last_processed') and pd.Timestamp(st['last_processed']) >= asof.normalize():
            report['status'] = f"session {asof.date()} already processed — nothing to do"
            return report

        self.breakers.start_session(asof.date())
        self.book.closed_today = []

        # 1 ── pending entries ───────────────────────────────────────────────
        if self.retired and st.get('pending'):          # a retired sleeve opens nothing, queued or new
            report['cancelled'] += [(p['spec']['symbol'], 'sleeve retired') for p in st['pending']]
            st['pending'] = []
        keep = []
        for p in st.get('pending', []):
            spec = p['spec']
            bars = market.bars_after(spec['symbol'], spec['signal_time'], asof)
            bar = None
            if len(bars):
                bar = bars.iloc[0].copy()
                bar['datetime'] = bars.index[0]
            res = self.broker.resolve_entry(p, bar)
            if res.status == 'FILLED':
                pos = self.book.open(res.fill, spec, res.fill.time, spec.get('meta', {}).get('atr', 0.0))
                report['filled'].append((pos.symbol, pos.qty, pos.entry_price))
                self.log(f'  ▲ {pos.symbol} filled {pos.qty} @ ₹{pos.entry_price:.2f} '
                         f'(stop ₹{pos.stop:.2f})')
            elif res.status == 'CANCELLED':
                report['cancelled'].append((spec['symbol'], res.reason))
                self.log(f'  ✗ {spec["symbol"]}: {res.reason}')
            else:
                p['sessions_waited'] = int(p.get('sessions_waited', 0)) + 1
                if p['sessions_waited'] > PENDING_EXPIRY_SESSIONS:
                    report['cancelled'].append((spec['symbol'], 'no tradeable bar — expired'))
                else:
                    keep.append(p)
        st['pending'] = keep

        # 2 ── exits, bar by bar ─────────────────────────────────────────────
        for pos in list(L.positions):
            bars = market.bars_after(pos.symbol, pos.meta.get('last_bar', pos.entry_time), asof)
            for when, row in bars.iterrows():
                bar = {'open': row['open'], 'high': row['high'], 'low': row['low'],
                       'close': row['close'], 'datetime': when}
                d = evaluate(pos, bar, self._exits_for(pos), atr=row.get('atr'), exit_level=row.get('ema_exit'))
                if d.action == 'EXIT':
                    fill = self.broker.exit(pos, d.price, d.reason, when)
                    t = self.book.close(pos, fill, when)
                    report['closed'].append((pos.symbol, t['exit_reason'], t['net_pnl'], t['net_r']))
                    self.log(f'  ▼ {pos.symbol} {t["exit_reason"]} @ ₹{t["exit_price"]:.2f} '
                             f'net ₹{t["net_pnl"]:+,.0f} ({t["net_r"]:+.2f}R)')
                    break
                advance(pos, bar, d)
                if d.action == 'TRAIL':
                    self.broker.update_protection(pos)
                pos.meta['last_bar'] = str(when)

        # 3 ── equity and breakers ───────────────────────────────────────────
        price_of = lambda s: market.last_close(s, asof)                       # noqa: E731
        equity = self.book.equity(price_of)
        verdict = self.breakers.check(equity)
        if self.retired:
            verdict = BreakerVerdict(False, verdict.size_mult, verdict.reasons + [self.retired], verdict.flatten)
        directive = self.governor(asof, equity) if self.governor is not None else None
        if directive is not None:
            halt = directive.halts(self.mode, self.cfg.governor)
            if halt:
                verdict = BreakerVerdict(False, verdict.size_mult, verdict.reasons + [halt], verdict.flatten)
            report['governor'] = directive.to_dict()
        if self.pullback:
            st['tighten_trails'] = bool(directive is not None and directive.tighten_trails)
        regime = market.regime_at(asof)
        report.update({'equity': round(equity, 2), 'cash': round(L.cash, 2), 'regime': regime,
                       'breakers': verdict.reasons, 'size_mult': verdict.size_mult})

        # 4 ── edge monitor and entries ──────────────────────────────────────
        # Kelly on the bot's own net results is reported every run. In notional
        # mode it does not size trades (that fed a fee death-spiral); when it
        # turns negative on a real sample it raises a warning for a human to
        # act on (STOP_TRADING), rather than an automatic state the book could
        # never trade its way out of.
        edge = estimate_edge(self.sizing, L.realised_r())
        report['edge'] = edge.__dict__
        report['warnings'] = []
        if edge.n_realised >= self.sizing.edge_warn_min_trades and not edge.edge_positive:
            report['warnings'].append(
                f'measured edge negative after {edge.n_realised} trades (Kelly {edge.kelly_full:+.3f}) '
                f'— review the strategy; create STOP_TRADING to pause entries')
        signals = market.signals(asof) if verdict.entries_allowed else []
        report['signals'] = len(signals)
        if self.pullback:
            signals = self._conviction(signals, asof, directive, report)
        plan = None
        if signals:
            occupied = list(L.positions) + [self._pending_as_position(p) for p in st['pending']]
            cash = self.broker.available_cash(L.cash) - self.book.reserved_for_pending()
            plan = allocate(signals, occupied, self.sizing, equity=equity, cash=cash, edge=edge,
                            regime_mult=regime['size_mult'] if self.sizing.use_regime_size else 1.0,
                            breaker_mult=verdict.size_mult,
                            max_new=regime['max_new_entries'], sector_of=sector_of,
                            turnover_of=lambda s: market.turnover(s, asof),
                            lot_size_of=self.ticks.lot, product='CNC',
                            governor_mult=directive.risk_mult if directive is not None else 1.0)
            report['declined'] = report.get('declined', []) + plan.declined
            for o in plan.orders:
                tick = self.ticks.tick(o.symbol, o.stop)
                spec = OrderSpec(o.symbol, o.side, o.qty, 'CNC', o.ref_price,
                                 round_stop(o.stop, o.side, tick), str(asof),
                                 tag=f'nbs{asof:%m%d}{o.symbol[:12]}',
                                 meta={'atr': o.signal.atr,
                                       'trigger': o.signal.trigger + (f"|{o.signal.features['tier']}"
                                                                      if 'tier' in o.signal.features else ''),
                                       'score': round(o.signal.score, 3),
                                       'risk_pct': o.sizing.risk_pct, 'binding': o.sizing.binding})
                try:
                    oid = self.broker.place_entry(spec)
                except Exception as e:                    # explicit, logged, never silent
                    report['declined'].append((o.symbol, f'order failed: {e}'))
                    self.log(f'  ✗ {o.symbol}: order failed — {e}')
                    continue
                st['pending'].append({'spec': spec.to_dict(), 'order_id': oid, 'placed': str(asof)})
                report['placed'].append((o.symbol, o.qty, o.ref_price, spec.stop, o.sizing.binding))
                self.log(f'  ◆ plan {o.symbol} {o.qty} sh (ref ₹{o.ref_price:.2f}, stop ₹{spec.stop:.2f}, '
                         f'risk {o.sizing.risk_pct * 100:.2f}%, binding: {o.sizing.binding})')

        self._watch_starvation(plan, report)

        # 5 ── persist ───────────────────────────────────────────────────────
        st['last_processed'] = str(asof.date())
        st['breakers'] = self.breakers.state()
        peak = float(self.breakers.state().get('peak_equity') or equity)
        L.append_equity({'session': str(asof.date()), 'equity': round(equity, 2),
                         'cash': round(L.cash, 2), 'open_positions': len(L.positions),
                         'open_value': round(equity - L.cash, 2),
                         'realised_today': round(sum(t['net_pnl'] for t in self.book.closed_today), 2),
                         'peak_equity': round(peak, 2),
                         'drawdown_pct': round((peak - equity) / peak * 100, 2) if peak else 0.0})
        L.save()
        report['open_positions'] = [(p.symbol, p.qty, p.entry_price, p.stop) for p in L.positions]
        report['pending'] = [(p['spec']['symbol'], p['spec']['qty']) for p in st['pending']]
        return report

    def _exits_for(self, pos):
        """Tighter trails while the governor says so (set by the last run) or
        while this holding carries vetoing news; otherwise the normal exits."""
        if self.pullback and (self.L.state.get('tighten_trails') or pos.meta.get('tight')):
            return self.tight_exits
        return self.exits

    def _conviction(self, signals, asof, directive, report):
        """Ticker locks, sentiment, conviction tiers and the governor's
        minimum tier, in that order. Returns the signals still eligible,
        strongest tier first; everything dropped is in report['declined']."""
        declined = report.setdefault('declined', [])
        locked = set(self.exclude(asof)) if self.exclude is not None else set()
        kept = []
        for sig in signals:
            if sig.symbol in locked:
                declined.append((sig.symbol, 'held or being bought by the momentum sleeve'))
            else:
                kept.append(sig)
        held = [p.symbol for p in self.L.positions]
        readings = {}
        if self.sentiment is not None and (kept or held):
            try:
                readings = self.sentiment.read([s.symbol for s in kept] + held, asof.date()) or {}
            except Exception as e:                   # belt and braces: providers already never raise
                self.log(f'  sentiment provider failed ({type(e).__name__}: {e}) — every reading neutral')
                report['sentiment_error'] = f'{type(e).__name__}: {e}'[:160]
                readings = {}
        report['sentiment'] = [(r.symbol, r.status, r.score, r.confidence, r.veto) for r in readings.values()]
        for pos in self.L.positions:                 # adverse news on a holding: trail tighter
            r = readings.get(pos.symbol)
            if r is not None and r.veto and not pos.meta.get('tight'):
                pos.meta['tight'] = f'news veto {asof.date()}: {r.veto_reason}'[:160]
                report.setdefault('tightened', []).append((pos.symbol, r.veto_reason))
        minimum = directive.min_tier if directive is not None else self.cfg.governor.normal_min_tier
        regime = directive.regime if directive is not None else 'no governor'
        graded = []
        for sig in kept:
            cv = grade(sig, readings.get(sig.symbol), self.cfg.sentiment)
            sig.features['tier'] = cv.tier
            if not meets(cv.tier, minimum):
                why = cv.reasons[-1] if cv.tier == 'VETO' else f'conviction {cv.tier} below {minimum} ({regime})'
                declined.append((sig.symbol, why))
                continue
            graded.append((cv.rank, sig))
        report['conviction'] = [(s.symbol, s.features.get('tier')) for s in signals if s.symbol not in locked]
        graded.sort(key=lambda t: (-t[0], -t[1].score))
        return [s for _, s in graded]

    def _watch_starvation(self, plan, report):
        """Count sessions in a row where signals arrived, slots were free and
        sizing or the broker still opened nothing. Placing an order or having
        no free slot resets it — a full book is a working book. Sessions with
        no signals leave the count as it is."""
        st = self.L.state
        if plan is None:
            return
        n = int(st.get('starved_sessions', 0))
        if report['placed'] or getattr(plan, 'slots_free', 0) <= 0:
            n = 0
        elif any(r.startswith(('sized to zero', 'order failed')) for _, r in report['declined']):
            n += 1
        st['starved_sessions'] = n
        if n >= STARVED_ALERT_SESSIONS:
            reasons = sorted({r for _, r in report['declined']
                              if r.startswith(('sized to zero', 'order failed'))})
            report['warnings'].append(
                f'NOT TRADING: {n} sessions in a row with signals and free slots but no entry '
                f'({"; ".join(reasons)}) — check equity against the ₹{self.sizing.min_notional_inr:,.0f} '
                f'floor and the caps')

    @staticmethod
    def _pending_as_position(p):
        from ..risk.exits import Position
        s = p['spec']
        return Position(s['symbol'], 'swing', s['side'], int(s['qty']), float(s['ref_price']),
                        float(s['stop']), float(s['stop']), pd.Timestamp(s['signal_time']), 0.0)
