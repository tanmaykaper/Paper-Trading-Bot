"""The one object that crosses from the sentiment layer into decision code.

A scorer — the lexicon today, an LLM if one is ever added — produces a
SentimentReading and nothing else. It never sees equity, positions, stops
or sizes, and nothing downstream ever sees its text. Conviction tiers are
computed from these fields by deterministic code (nsebot/risk/conviction.py);
sizing, exposure, stops and halts never read them at all.

Construction enforces the fallback rule: a reading whose status is not
'ok' is NEUTRAL — score 0, confidence 0, no veto — whatever the caller
passed. An out-of-range or NaN value is an error at construction, which the
provider turns into a neutral 'error' reading; it can never reach a trade.
"""

import math
from dataclasses import asdict, dataclass

OK = 'ok'
STATUSES = (OK, 'no_news', 'disabled', 'timeout', 'rate_limited', 'unavailable', 'budget', 'error')


@dataclass(frozen=True)
class SentimentReading:
    symbol: str
    as_of: str                    # ISO timestamp the reading was taken (its point in time)
    status: str                   # one of STATUSES
    score: float = 0.0            # recency-weighted tone shrunk toward 0, in [-1, 1]
    confidence: float = 0.0       # n/(n+k) on the decay-weighted headline count, in [0, 1]
    n_headlines: int = 0
    veto: bool = False            # fresh, corroborated bad news: block new longs
    veto_reason: str = ''
    detail: str = ''              # which sources answered, or why none did

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f'unknown sentiment status {self.status!r}')
        if self.status != OK:
            for k, v in (('score', 0.0), ('confidence', 0.0), ('veto', False), ('veto_reason', '')):
                object.__setattr__(self, k, v)
            return
        for name, lo, hi in (('score', -1.0, 1.0), ('confidence', 0.0, 1.0)):
            v = float(getattr(self, name))
            if math.isnan(v) or not (lo <= v <= hi):
                raise ValueError(f'sentiment {name} {v} outside [{lo}, {hi}]')
            object.__setattr__(self, name, v)
        if int(self.n_headlines) < 0:
            raise ValueError('n_headlines must be >= 0')

    @property
    def usable(self):
        """True when the reading carries information (status ok, some confidence)."""
        return self.status == OK and self.confidence > 0.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in ('symbol', 'as_of', 'status') if k in d},
                   **{k: d[k] for k in ('score', 'confidence', 'n_headlines', 'veto', 'veto_reason', 'detail')
                      if k in d})


def neutral(symbol, as_of, status, detail=''):
    return SentimentReading(str(symbol), str(as_of), status, detail=detail)
