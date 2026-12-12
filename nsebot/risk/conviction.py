"""Conviction tiers: technical setup first, sentiment as confluence and veto.

Pure functions, no I/O. Inputs are a Signal (from bar data) and an optional
SentimentReading; the output is a tier the governor can set a minimum for.
Tiers never change a position's size — only whether and in what order a
setup is taken.

  Technical grade, from the signal's three quality points, each computed
  on the signal bar:
    S5 pullback-reversal (signals/pullback.py)
      trend_aligned   EMA-50 above EMA-200
      strong_volume   trigger-bar volume >= 1.5x its 20-session average
      strong_close    closed in the top quarter of the bar's range
    L1 leader pullback (signals/leader.py)
      trend_aligned   EMA-50 above EMA-200
      top_leader      12-1 momentum in the top 5% of the market
      strong_close    closed in the top quarter of the bar's range
    E1 earnings drift (signals/earnings.py)
      trend_aligned   EMA-50 above EMA-200
      top_leader      12-1 momentum in the top 10% of the market
      strong_reaction results reaction (EAR) of +8% or more
    3 points -> A+, 2 -> A, 0-1 -> B. A signal without quality points (S4b)
    is B.

  Sentiment, applied after:
      veto                      -> VETO: never taken, in any regime
      usable and score >= +0.10 -> one notch up   (B -> A -> A+)
      usable and score <= -0.10 -> one notch down (A+ -> A -> B -> C)
      neutral / unavailable     -> unchanged: a missing opinion is neither
                                   a boost nor a penalty
    "usable" also needs confidence >= 0.35 (about two fresh headlines).

  The governor sets the bar: B in NORMAL, A+ in RECOVERY. C is below every
  bar: a plain setup with adverse news is skipped.
"""

from dataclasses import dataclass

TIERS = ('C', 'B', 'A', 'A+')
VETO = 'VETO'
QUALITY_POINTS = ('trend_aligned', 'strong_volume', 'strong_close')
POINTS_BY_TRIGGER = {'leader_pullback': ('trend_aligned', 'top_leader', 'strong_close'),
                     'earnings_drift': ('trend_aligned', 'top_leader', 'strong_reaction')}


@dataclass(frozen=True)
class Conviction:
    tier: str                    # one of TIERS, or VETO
    technical: str               # the grade before sentiment
    sentiment: str               # 'veto' | 'confirmed' | 'adverse' | 'neutral' | 'none'
    reasons: tuple = ()

    @property
    def rank(self):
        return tier_rank(self.tier)


def tier_rank(tier):
    """Higher is stronger; VETO and anything unknown rank below C."""
    return TIERS.index(tier) if tier in TIERS else -1


def meets(tier, minimum):
    if minimum not in TIERS:
        raise ValueError(f'unknown minimum tier {minimum!r}')
    return tier != VETO and tier_rank(tier) >= tier_rank(minimum)


def technical_grade(signal):
    names = POINTS_BY_TRIGGER.get(getattr(signal, 'trigger', None), QUALITY_POINTS)
    points = [p for p in names if bool((signal.features or {}).get(p, False))]
    grade = 'A+' if len(points) == 3 else 'A' if len(points) == 2 else 'B'
    return grade, tuple(points)


def grade(signal, reading=None, cfg=None):
    """Conviction for one signal. `cfg` is a SentimentConfig (thresholds)."""
    tech, points = technical_grade(signal)
    reasons = [f'technical {tech} ({", ".join(points) or "no quality points"})']
    if reading is None:
        return Conviction(tech, tech, 'none', tuple(reasons))
    if reading.veto:
        return Conviction(VETO, tech, 'veto', tuple(reasons + [f'sentiment veto: {reading.veto_reason}']))
    if cfg is None or not reading.usable or reading.confidence < cfg.min_confidence:
        why = reading.status if reading.status != 'ok' else f'confidence {reading.confidence:.2f}'
        return Conviction(tech, tech, 'neutral', tuple(reasons + [f'sentiment neutral ({why})']))
    i = tier_rank(tech)
    if reading.score >= cfg.confirm_min_score:
        return Conviction(TIERS[min(i + 1, len(TIERS) - 1)], tech, 'confirmed',
                          tuple(reasons + [f'sentiment confirms ({reading.score:+.2f})']))
    if reading.score <= cfg.adverse_max_score:
        return Conviction(TIERS[max(i - 1, 0)], tech, 'adverse',
                          tuple(reasons + [f'sentiment adverse ({reading.score:+.2f})']))
    return Conviction(tech, tech, 'neutral', tuple(reasons + [f'sentiment flat ({reading.score:+.2f})']))
