"""Headline tone and per-symbol aggregation — deterministic, no network.

Ported from legacy/sentiment_engine.py (HeadlineScorer, the aggregator and
the veto gate), with two changes for point-in-time safety:

  * a headline stamped AFTER the reading's as_of is dropped, never scored —
    the guard that makes a dated archive replayable without look-ahead;
  * undated headlines count only when the caller allows them (a live fetch,
    where everything returned is by definition already published) and even
    then never toward the hard veto, whose counts need a confirmed date.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .lexicon import (CLAUSE_BOUNDARY, LM_CONSTRAINING, LM_LITIGIOUS, LM_NEGATIVE, LM_PHRASES_NEGATIVE,
                      LM_PHRASES_POSITIVE, LM_POSITIVE, LM_UNCERTAINTY, NEGATION_WINDOW, NEGATORS)
from .reading import OK, SentimentReading, neutral

_TOKEN = re.compile(r"[a-z']+")
_PHRASE_NEGATORS = ('not ', 'no ', "n't ")


@dataclass(frozen=True)
class Headline:
    title: str
    summary: str = ''
    published: datetime = None    # tz-aware UTC, or None when the source gave no usable date
    source: str = ''
    origin: str = ''              # which fetcher returned it


class HeadlineScorer:
    """Lexicon tone of one piece of text, with clause-bounded negation:
    "not profitable" scores negative, "no fraud found" positive."""

    def score(self, text):
        text = text or ''
        clauses = [_TOKEN.findall(c) for c in CLAUSE_BOUNDARY.split(text.lower()) if c.strip()]
        pos = neg = lit = 0
        for tokens in clauses:
            for i, tok in enumerate(tokens):
                negated = any(w in NEGATORS for w in tokens[max(0, i - NEGATION_WINDOW):i])
                if tok in LM_POSITIVE:
                    neg, pos = (neg + 1, pos) if negated else (neg, pos + 1)
                elif tok in LM_NEGATIVE:
                    pos, neg = (pos + 1, neg) if negated else (pos, neg + 1)
                if tok in LM_LITIGIOUS:
                    lit += 1
        low = text.lower()
        for phrases, sign in ((LM_PHRASES_NEGATIVE, -1), (LM_PHRASES_POSITIVE, +1)):
            for phrase in phrases:
                k = low.find(phrase)
                if k < 0:
                    continue
                flipped = any(n in low[max(0, k - 15):k] for n in _PHRASE_NEGATORS)
                if (sign > 0) != flipped:
                    pos += 1
                else:
                    neg += 1
        tone = (pos - neg) / (pos + neg) if (pos + neg) else 0.0
        return {'pos': pos, 'neg': neg, 'litigious': lit, 'net_tone': tone,
                'uncertainty': sum(t in LM_UNCERTAINTY for c in clauses for t in c),
                'constraining': sum(t in LM_CONSTRAINING for c in clauses for t in c)}


def _aware(dt):
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def aggregate(symbol, headlines, as_of, cfg, allow_undated=False, scorer=None):
    """One SentimentReading from many headlines, as of `as_of` (tz-aware)."""
    scorer = scorer or HeadlineScorer()
    as_of = _aware(as_of) or datetime.now(timezone.utc)
    stamp = as_of.isoformat()
    oldest = as_of - timedelta(days=cfg.lookback_days)
    recent = as_of - timedelta(days=cfg.veto_recency_days)

    rows, seen = [], set()
    for h in headlines or ():
        key = re.sub(r'[^a-z0-9]+', '', (h.title or '').lower())[:80]
        if not key or key in seen:
            continue                                  # the same story from two sources counts once
        pub = _aware(h.published)
        if pub is None and not allow_undated:
            continue
        if pub is not None and (pub > as_of or pub < oldest):
            continue                                  # from the future (look-ahead) or too old
        seen.add(key)
        s = scorer.score(f'{h.title}. {h.summary}'.strip())
        age = 0.0 if pub is None else max((as_of - pub).total_seconds() / 86400.0, 0.0)
        w = 0.5 if pub is None else 0.5 ** (age / cfg.half_life_days)
        rows.append((s, w, pub, h.title))
    if not rows:
        return neutral(symbol, stamp, 'no_news', 'no headline inside the window')

    total = sum(w for _, w, _, _ in rows)
    raw = sum(s['net_tone'] * w for s, w, _, _ in rows) / total
    shrink = total / (total + cfg.shrinkage_k)
    score, conf = max(-1.0, min(1.0, shrink * raw)), shrink

    dated_recent = [(s, t) for s, _, pub, t in rows if pub is not None and pub >= recent]
    litigious = sum(1 for s, _ in dated_recent if s['litigious'] > 0)
    strong_neg = sum(1 for s, _ in dated_recent if s['net_tone'] <= -0.5 and s['pos'] + s['neg'] >= 2)
    worst = min(rows, key=lambda r: r[0]['net_tone'])[3]
    reason = ''
    if score <= cfg.veto_tone and conf >= cfg.veto_min_confidence:
        reason = f'tone {score:+.2f} at confidence {conf:.2f}'
    elif litigious >= cfg.veto_min_litigious:
        reason = f'{litigious} recent litigious/regulatory headlines'
    elif strong_neg >= cfg.veto_min_negative:
        reason = f'{strong_neg} recent strongly negative headlines'
    if reason:
        reason = f'{reason} — "{worst[:90]}"'
    return SentimentReading(symbol, stamp, OK, round(score, 4), round(conf, 4), len(rows), bool(reason), reason)
