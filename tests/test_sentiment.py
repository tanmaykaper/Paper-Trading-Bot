"""Sentiment layer: scoring, point-in-time aggregation, the neutral fallback
on every failure, and the conviction tiers built from it."""

import csv
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from nsebot.config import SentimentConfig
from nsebot.risk.conviction import VETO, grade, meets, technical_grade, tier_rank
from nsebot.sentiment import NeutralProvider, NewsSentimentProvider, SentimentReading
from nsebot.sentiment.reading import STATUSES, neutral
from nsebot.sentiment.scoring import Headline, HeadlineScorer, aggregate
from nsebot.sentiment.sources import SourceError, SourceRateLimited, SourceTimeout, _get
from nsebot.signals import Signal

NOW = datetime(2027, 1, 15, 10, 0, tzinfo=timezone.utc)
CFG = SentimentConfig()


def hl(title, days_ago=0.5, summary=''):
    return Headline(title, summary, None if days_ago is None else NOW - timedelta(days=days_ago), 'wire', 'test')


# ── scoring ────────────────────────────────────────────────────────────────
def test_the_scorer_handles_negation_inside_a_clause_only():
    s = HeadlineScorer()
    assert s.score('Company reports strong profit growth')['net_tone'] > 0
    assert s.score('Company is not profitable this year')['net_tone'] < 0
    assert s.score('Regulator finds no fraud')['net_tone'] > 0
    assert s.score('Profit improves, but losses widen in exports')['pos'] >= 1          # clause boundary


def test_the_scorer_counts_litigious_words():
    assert HeadlineScorer().score('SEBI files lawsuit and issues penalty notice')['litigious'] >= 1


# ── point-in-time aggregation ──────────────────────────────────────────────
def test_a_headline_from_after_the_reading_time_is_never_scored():
    """The look-ahead guard: a story published after as_of does not exist yet."""
    future = [Headline('Company wins record order, profit surges', '', NOW + timedelta(hours=1), 'w', 't')]
    r = aggregate('ABC', future, NOW, CFG)
    assert r.status == 'no_news' and r.score == 0 and r.n_headlines == 0
    mixed = future + [hl('Company reports loss, guidance cut', 0.2)]
    assert aggregate('ABC', mixed, NOW, CFG).n_headlines == 1


def test_stale_and_duplicate_headlines_are_dropped():
    r = aggregate('ABC', [hl('Profit growth strong', 30), hl('Profit growth strong', 0.1),
                          hl('Profit growth strong!', 0.2)], NOW, CFG)
    assert r.n_headlines == 1


def test_undated_headlines_count_only_when_allowed_and_never_toward_the_veto():
    bad = [hl(f'SEBI lawsuit fraud probe penalty number {i}', None) for i in range(5)]
    assert aggregate('ABC', bad, NOW, CFG).status == 'no_news'
    r = aggregate('ABC', bad, NOW, replace(CFG, veto_tone=-2.0), allow_undated=True)
    assert r.status == 'ok' and r.n_headlines == 5 and not r.veto      # litigious/negative counts need dates


def test_score_shrinks_toward_zero_with_little_news():
    one = aggregate('ABC', [hl('Strong profit growth, record order win')], NOW, CFG)
    many = aggregate('ABC', [hl(f'Strong profit growth, record order win {i}', 0.1 * i) for i in range(8)], NOW, CFG)
    assert 0 < one.score < many.score and one.confidence < many.confidence


def test_fresh_corroborated_bad_news_vetoes():
    lit = [hl('SEBI issues show cause notice in fraud probe', 0.5), hl('Company faces lawsuit over default', 1.0)]
    r = aggregate('ABC', lit, NOW, CFG)
    assert r.veto and 'litigious' in r.veto_reason
    neg = [hl(f'Shares crash as losses widen and demand weakens, plant {i}', 0.3 * i) for i in range(3)]
    assert aggregate('ABC', neg, NOW, replace(CFG, veto_min_litigious=99)).veto


def test_one_old_bad_story_does_not_veto():
    r = aggregate('ABC', [hl('SEBI issues show cause notice in fraud probe', 4.5)], NOW, CFG)
    assert not r.veto


# ── the reading contract ───────────────────────────────────────────────────
def test_a_reading_that_is_not_ok_is_forced_neutral():
    for status in STATUSES[1:]:
        r = SentimentReading('ABC', 'x', status, score=-0.9, confidence=0.9, veto=True, veto_reason='boom')
        assert (r.score, r.confidence, r.veto, r.veto_reason, r.usable) == (0.0, 0.0, False, '', False)


def test_an_out_of_range_or_nan_reading_cannot_be_built():
    for kw in ({'score': 1.5}, {'score': float('nan')}, {'confidence': -0.1}, {'n_headlines': -1}):
        with pytest.raises(ValueError):
            SentimentReading('ABC', 'x', 'ok', **kw)
    with pytest.raises(ValueError):
        SentimentReading('ABC', 'x', 'great')


def test_a_reading_round_trips_through_a_dict():
    r = SentimentReading('ABC', 'x', 'ok', -0.4, 0.6, 3, True, 'why', 'yahoo:3')
    assert SentimentReading.from_dict(json.loads(json.dumps(r.to_dict()))) == r


# ── the provider never raises ──────────────────────────────────────────────
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Src:
    def __init__(self, name, behaviour, clock=None, cost_s=0.0):
        self.name, self.behaviour, self.calls, self.clock, self.cost_s = name, behaviour, [], clock, cost_s

    def fetch(self, symbol, timeout, company=None):
        self.calls.append(symbol)
        if self.clock is not None:
            self.clock.t += self.cost_s
        b = self.behaviour(symbol) if callable(self.behaviour) else self.behaviour
        if isinstance(b, Exception):
            raise b
        return b


def provider(sources, tmp_path=None, **cfg):
    clock = FakeClock()
    for s in sources:
        if s.clock is None:
            s.clock = clock
    return NewsSentimentProvider(replace(CFG, **cfg), sources=sources,
                                 cache_path=str(tmp_path / 'cache.json') if tmp_path else None,
                                 log_path=str(tmp_path / 'log.csv') if tmp_path else None,
                                 clock=clock, now=lambda: NOW, sleep=clock.sleep), clock


@pytest.mark.parametrize('exc, status', [(SourceTimeout('slow'), 'timeout'),
                                         (SourceRateLimited('HTTP 429'), 'rate_limited'),
                                         (SourceError('HTTP 500'), 'unavailable')])
def test_a_failing_source_gives_a_neutral_reading(exc, status):
    p, _ = provider([Src('a', exc)])
    r = p.read(['ABC'], '2027-01-15')['ABC']
    assert r.status == status and r.score == 0 and not r.veto and not r.usable


def test_a_bug_in_a_source_is_an_error_reading_not_a_crash():
    p, _ = provider([Src('a', ZeroDivisionError('bug'))])
    r = p.read(['ABC'], '2027-01-15')['ABC']
    assert r.status == 'error' and 'ZeroDivisionError' in r.detail


def test_one_source_down_still_reads_the_other():
    good = [hl('Strong profit growth, record order win', 0.2)]
    p, _ = provider([Src('a', SourceTimeout('slow')), Src('b', good)])
    r = p.read(['ABC'], '2027-01-15')['ABC']
    assert r.status == 'ok' and r.score > 0 and 'failed' in r.detail


def test_a_rate_limited_source_is_not_called_again_this_run():
    a = Src('a', SourceRateLimited('HTTP 429'))
    b = Src('b', [hl('Order win', 0.2)])
    p, _ = provider([a, b])
    out = p.read(['A1', 'A2', 'A3'], '2027-01-15')
    assert a.calls == ['A1'] and b.calls == ['A1', 'A2', 'A3']
    assert all(r.status == 'ok' for r in out.values())


def test_the_symbol_cap_and_the_time_budget_return_neutral_budget_readings():
    p, _ = provider([Src('a', [hl('Order win', 0.2)])], max_symbols=2)
    out = p.read(['A1', 'A2', 'A3'], '2027-01-15')
    assert [out[s].status for s in ('A1', 'A2', 'A3')] == ['ok', 'ok', 'budget']
    clock = FakeClock()
    slow = Src('a', [hl('Order win', 0.2)], clock=clock, cost_s=50.0)
    p = NewsSentimentProvider(replace(CFG, run_budget_s=90.0), sources=[slow], clock=clock, now=lambda: NOW,
                              sleep=clock.sleep)
    out = p.read(['A1', 'A2', 'A3'], '2027-01-15')
    assert [out[s].status for s in ('A1', 'A2', 'A3')] == ['ok', 'ok', 'budget']


def test_a_same_session_rerun_uses_the_cache_and_each_reading_is_logged_once(tmp_path):
    src = Src('a', [hl('Strong profit growth, record order win', 0.2)])
    p, _ = provider([src], tmp_path)
    first = p.read(['ABC', 'XYZ'], '2027-01-15')
    p2, _ = provider([src], tmp_path)
    second = p2.read(['ABC', 'XYZ'], '2027-01-15')
    assert src.calls == ['ABC', 'XYZ'] and first == second
    with open(tmp_path / 'log.csv') as fh:
        rows = list(csv.DictReader(fh))
    assert [r['symbol'] for r in rows] == ['ABC', 'XYZ']          # a re-run adds no duplicate rows
    assert rows[0]['session'] == '2027-01-15' and rows[0]['logged_at'] == NOW.isoformat()


def test_a_corrupt_cache_is_a_cold_cache(tmp_path):
    (tmp_path / 'cache.json').write_text('{not json')
    p, _ = provider([Src('a', [hl('Order win', 0.2)])], tmp_path)
    assert p.read(['ABC'], '2027-01-15')['ABC'].status == 'ok'


def test_the_neutral_provider_has_no_opinion_and_cannot_claim_one():
    out = NeutralProvider().read(['A', 'B', 'A'], '2027-01-15')
    assert list(out) == ['A', 'B'] and all(r.status == 'disabled' and not r.usable for r in out.values())
    with pytest.raises(ValueError):
        NeutralProvider(status='ok')


def test_http_failures_are_classified():
    import requests

    class Resp:
        def __init__(self, code, text=''):
            self.status_code, self.text = code, text

    class Sess:
        def __init__(self, out):
            self.out = out

        def get(self, url, headers=None, timeout=None):
            if isinstance(self.out, Exception):
                raise self.out
            return self.out

    cases = [(requests.Timeout('t'), SourceTimeout), (requests.ConnectionError('c'), SourceError),
             (Resp(429), SourceRateLimited), (Resp(503, 'Rate limit exceeded'), SourceRateLimited),
             (Resp(500), SourceError)]
    for out, exc in cases:
        with pytest.raises(exc):
            _get('https://example.invalid', 1.0, Sess(out))
    assert _get('https://example.invalid', 1.0, Sess(Resp(200))).status_code == 200


# ── conviction tiers ───────────────────────────────────────────────────────
def sig(points=()):
    feats = {p: True for p in points}
    return Signal(symbol='ABC', mode='swing', side='LONG', trigger='pullback_reversal',
                  asof=pd.Timestamp('2027-01-15'), ref_price=100.0, stop=95.0, atr=2.0, score=3.0, features=feats)


def reading(score=0.0, conf=0.6, veto=False, status='ok'):
    return SentimentReading('ABC', 'x', status, score, conf, 4, veto, 'bad news' if veto else '')


def test_the_technical_grade_counts_quality_points():
    assert technical_grade(sig())[0] == 'B'
    assert technical_grade(sig(('trend_aligned',)))[0] == 'B'
    assert technical_grade(sig(('trend_aligned', 'strong_volume')))[0] == 'A'
    assert technical_grade(sig(('trend_aligned', 'strong_volume', 'strong_close')))[0] == 'A+'


def test_sentiment_moves_a_setup_one_notch_and_never_creates_one():
    a = sig(('trend_aligned', 'strong_volume'))
    assert grade(a, reading(0.3), CFG).tier == 'A+'
    assert grade(a, reading(-0.3), CFG).tier == 'B'
    assert grade(a, reading(0.05), CFG).tier == 'A'
    assert grade(sig(), reading(-0.3), CFG).tier == 'C'
    assert grade(sig(('trend_aligned', 'strong_volume', 'strong_close')), reading(0.9), CFG).tier == 'A+'


def test_missing_or_weak_sentiment_is_neither_a_boost_nor_a_penalty():
    a = sig(('trend_aligned', 'strong_volume'))
    for r in (None, reading(status='timeout'), reading(status='rate_limited'), reading(0.5, conf=0.2)):
        assert grade(a, r, CFG).tier == 'A'


def test_a_veto_blocks_even_a_perfect_setup():
    cv = grade(sig(('trend_aligned', 'strong_volume', 'strong_close')), reading(veto=True), CFG)
    assert cv.tier == VETO and not meets(cv.tier, 'C') and tier_rank(VETO) < tier_rank('C')


def test_meets_orders_the_tiers():
    assert meets('A+', 'A+') and meets('A+', 'B') and meets('B', 'B')
    assert not meets('A', 'A+') and not meets('C', 'B')
    with pytest.raises(ValueError):
        meets('A', 'Z')
    assert neutral('ABC', 'x', 'timeout').status == 'timeout'
