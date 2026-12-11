"""Sentiment providers: what the swing engine calls. Never raises.

  NeutralProvider        every reading neutral with a stated status. Used
                         when sentiment is switched off, and in EVERY
                         historical backtest: no free, dated news archive
                         exists, and scoring today's headlines against an old
                         price bar would be look-ahead. Backtests therefore
                         measure the swing engine with sentiment inert.
  NewsSentimentProvider  live headlines -> scoring.aggregate, with
                         * a per-request timeout and a whole-run time budget;
                         * a per-source pause (TokenBucket) and a circuit
                           breaker: a source that rate-limits once is not
                           called again this run;
                         * a same-session cache, so a re-run fetches nothing;
                         * an append-only point-in-time log of every reading
                           (state/swing/sentiment_log.csv). That log is the
                           archive a future, honest evaluation of sentiment
                           will need; it starts the day this goes live.
                         Any failure, of a source or of the code, is a
                         neutral reading with the reason in `detail`.
"""

import csv
import json
import logging
import os
import time
from datetime import datetime, timezone

from ..ratelimit import TokenBucket
from .reading import STATUSES, neutral
from .scoring import aggregate
from .sources import DEFAULT_SOURCES, SourceError, SourceRateLimited, SourceTimeout

logger = logging.getLogger(__name__)

LOG_FIELDS = ['logged_at', 'session', 'symbol', 'status', 'score', 'confidence', 'n_headlines', 'veto',
              'veto_reason', 'detail']
CACHE_KEEP_SESSIONS = 5


class NeutralProvider:
    """No opinion, ever. `status` says why (default 'disabled')."""

    def __init__(self, status='disabled', detail='sentiment off'):
        if status not in STATUSES or status == 'ok':
            raise ValueError('a neutral provider needs a non-ok status')
        self.status, self.detail = status, detail

    def read(self, symbols, session):
        stamp = str(session)
        return {s: neutral(s, stamp, self.status, self.detail) for s in dict.fromkeys(symbols)}


class NewsSentimentProvider:

    def __init__(self, cfg, sources=None, cache_path=None, log_path=None, clock=time.monotonic,
                 now=lambda: datetime.now(timezone.utc), pause_s=0.5, sleep=time.sleep, names=None):
        self.cfg = cfg
        self.sources = list(sources) if sources is not None else [s() for s in DEFAULT_SOURCES]
        self.cache_path, self.log_path = cache_path, log_path
        self.clock, self.now, self.sleep = clock, now, sleep
        self.names = names or {}
        self.buckets = {id(s): TokenBucket(1.0 / pause_s if pause_s > 0 else 1e9, burst=1, clock=clock,
                                           sleep=sleep) for s in self.sources}
        self.tripped = {}                              # source name -> why it is off for this run

    def read(self, symbols, session):
        session = str(session)
        start = self.clock()
        cache = self._load_cache()
        today = cache.setdefault(session, {})
        out, fresh = {}, []
        for i, sym in enumerate(dict.fromkeys(symbols)):
            try:
                if sym in today:
                    out[sym] = _from_cache(today[sym])
                    continue
                as_of = self.now()
                if i >= self.cfg.max_symbols:
                    out[sym] = neutral(sym, as_of.isoformat(), 'budget', f'over the {self.cfg.max_symbols}-symbol cap')
                elif self.clock() - start > self.cfg.run_budget_s:
                    out[sym] = neutral(sym, as_of.isoformat(), 'budget', f'over the {self.cfg.run_budget_s:.0f}s budget')
                else:
                    out[sym] = self._one(sym, as_of)
            except Exception as e:                     # the engine must never see an exception
                logger.warning(f'  sentiment {sym}: {type(e).__name__}: {e} — neutral')
                out[sym] = neutral(sym, self.now().isoformat(), 'error', f'{type(e).__name__}: {e}'[:160])
            if out[sym].status not in ('budget',):
                today[sym] = out[sym].to_dict()
            fresh.append(out[sym])
        self._save_cache(cache)
        self._log(session, [r for r in fresh])
        return out

    def _one(self, sym, as_of):
        headlines, failures, answered = [], [], []
        for src in self.sources:
            if src.name in self.tripped:
                failures.append(('rate_limited', f'{src.name} off this run ({self.tripped[src.name]})'))
                continue
            try:
                self.buckets[id(src)].acquire()
                got = src.fetch(sym, self.cfg.request_timeout_s, company=self.names.get(sym))
                headlines += got
                answered.append(f'{src.name}:{len(got)}')
            except SourceRateLimited as e:
                self.tripped[src.name] = str(e)
                failures.append(('rate_limited', f'{src.name}: {e}'))
            except SourceTimeout as e:
                failures.append(('timeout', f'{src.name}: timeout'))
            except SourceError as e:
                failures.append(('unavailable', f'{src.name}: {e}'[:120]))
        if not answered:
            kinds = [k for k, _ in failures]
            status = next((k for k in ('rate_limited', 'timeout', 'unavailable') if k in kinds), 'unavailable')
            return neutral(sym, as_of.isoformat(), status, '; '.join(m for _, m in failures)[:200])
        r = aggregate(sym, headlines, as_of, self.cfg, allow_undated=True)
        detail = ' '.join(answered) + (f' (failed: {"; ".join(m for _, m in failures)})' if failures else '')
        return type(r)(**{**r.to_dict(), 'detail': detail[:200]})

    # ── cache and point-in-time log ─────────────────────────────────────────
    def _load_cache(self):
        if not self.cache_path or not os.path.exists(self.cache_path):
            return {}
        try:
            with open(self.cache_path) as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}                                  # a corrupt cache is a cold cache, not a crash

    def _save_cache(self, cache):
        if not self.cache_path:
            return
        keep = dict(sorted(cache.items())[-CACHE_KEEP_SESSIONS:])
        try:
            os.makedirs(os.path.dirname(self.cache_path) or '.', exist_ok=True)
            tmp = self.cache_path + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(keep, fh, indent=0, sort_keys=True)
            os.replace(tmp, self.cache_path)
        except OSError as e:
            logger.warning(f'  sentiment cache not saved: {e}')

    def _log(self, session, readings):
        if not self.log_path or not readings:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path) or '.', exist_ok=True)
            new = not os.path.exists(self.log_path)
            with open(self.log_path, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
                if new:
                    w.writeheader()
                for r in readings:
                    w.writerow({'logged_at': r.as_of, 'session': session, 'symbol': r.symbol,
                                'status': r.status, 'score': r.score, 'confidence': r.confidence,
                                'n_headlines': r.n_headlines, 'veto': int(r.veto),
                                'veto_reason': r.veto_reason, 'detail': r.detail})
        except OSError as e:
            logger.warning(f'  sentiment log not written: {e}')


def _from_cache(d):
    from .reading import SentimentReading
    return SentimentReading.from_dict(d)
