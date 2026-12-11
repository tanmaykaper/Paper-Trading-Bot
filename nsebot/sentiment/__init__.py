"""News sentiment as a structured, optional input to swing conviction.

The layer outputs SentimentReading objects only (score, confidence, veto,
status). It decides nothing: conviction tiers live in risk/conviction.py,
size in risk/sizing.py, halts in risk/governor.py and risk/breakers.py.
"""

from .provider import NeutralProvider, NewsSentimentProvider
from .reading import OK, STATUSES, SentimentReading, neutral
from .scoring import Headline, HeadlineScorer, aggregate

__all__ = ['NeutralProvider', 'NewsSentimentProvider', 'OK', 'STATUSES', 'SentimentReading', 'neutral',
           'Headline', 'HeadlineScorer', 'aggregate']
