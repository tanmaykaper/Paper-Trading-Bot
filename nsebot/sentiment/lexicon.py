"""Finance-specific word lists for headline tone.

Ported verbatim (sets sorted) from legacy/sentiment_engine.py, whose header explains
the choice: Loughran & McDonald (2011) showed generic sentiment dictionaries misread
routine financial words ("tax", "liability", "vice president") as negative, so these
lists follow LM's finance-built categories with a hand-curated subset of their
members. Plain frozensets, so every word that fires is auditable.
"""

import re

LM_NEGATIVE = frozenset({
    'abandon', 'abandoned', 'abandoning', 'abandonment', 'abnormal', 'abrupt', 'abruptly',
    'adverse', 'adversely', 'allegation', 'allegations', 'allege', 'alleged', 'alleges',
    'alleging', 'axe', 'axed', 'backlash', 'bankrupt', 'bankruptcy', 'bearish', 'beaten',
    'bleed', 'bleeding', 'breach', 'breached', 'catastrophe', 'catastrophic', 'closure',
    'closures', 'collapse', 'collapsed', 'complaint', 'complaints', 'concern', 'concerning',
    'concerns', 'contraction', 'crackdown', 'crater', 'cratered', 'craters', 'crisis',
    'decline', 'declined', 'declines', 'declining', 'default', 'defaulted', 'deficiency',
    'deficient', 'delay', 'delayed', 'delays', 'delinquent', 'delist', 'delisted',
    'deteriorate', 'deteriorated', 'deterioration', 'difficult', 'difficulty', 'disappointed',
    'disappointing', 'discontinue', 'discontinued', 'dive', 'dived', 'diving', 'downgrade',
    'downgraded', 'downside', 'downturn', 'drop', 'dropped', 'erode', 'eroded', 'erosion',
    'evasion', 'exodus', 'fail', 'failed', 'failing', 'failure', 'fine', 'fined', 'fraud',
    'fraudulent', 'halt', 'halted', 'harm', 'harmful', 'headwind', 'headwinds', 'hurt',
    'impair', 'impaired', 'impairment', 'infringement', 'insolvency', 'insolvent',
    'investigate', 'investigated', 'investigation', 'jeopardy', 'lag', 'lagging', 'layoff',
    'layoffs', 'liquidation', 'loss', 'losses', 'lost', 'meltdown', 'misconduct', 'mislead',
    'misleading', 'mismanaged', 'mismanagement', 'miss', 'missed', 'misses', 'negative',
    'negatively', 'nosedive', 'outage', 'penalties', 'penalty', 'plummet', 'plummeted',
    'plummets', 'plunge', 'plunged', 'plunges', 'probe', 'pullback', 'recall', 'recalled',
    'recession', 'reject', 'rejected', 'resign', 'resignation', 'resigned', 'restatement',
    'restructuring', 'rout', 'sank', 'scandal', 'scrapped', 'scrutiny', 'selloff', 'setback',
    'shortfall', 'shrink', 'shrinking', 'shutdown', 'sink', 'slash', 'slashed', 'slowdown',
    'sluggish', 'slump', 'slumped', 'strain', 'strike', 'struggling', 'sunk', 'suspend',
    'suspended', 'terminate', 'terminated', 'termination', 'tumble', 'tumbled', 'unable',
    'underperform', 'underperformed', 'underperforming', 'unfavorable', 'unfavourable',
    'volatile', 'volatility', 'warn', 'warning', 'warns', 'weak', 'weaken', 'weakened',
    'weakness', 'wipeout', 'write-off', 'writedown', 'wrongdoing',
})

LM_POSITIVE = frozenset({
    'achieve', 'achieved', 'achievement', 'achieves', 'advantage', 'advantages', 'attain',
    'attained', 'beat', 'beats', 'beneficial', 'benefit', 'benefits', 'best', 'boom',
    'booming', 'boost', 'boosted', 'boosts', 'breakthrough', 'bullish', 'delight', 'delighted',
    'effective', 'efficiency', 'efficient', 'enhance', 'enhanced', 'enhancement', 'exceed',
    'exceeded', 'exceeds', 'excellent', 'exceptional', 'expand', 'expanded', 'expanding',
    'expansion', 'favorable', 'favourable', 'gain', 'gained', 'gains', 'great', 'greater',
    'grew', 'grow', 'growing', 'growth', 'improve', 'improved', 'improvement', 'improving',
    'innovation', 'innovative', 'jump', 'jumped', 'leadership', 'lucrative', 'milestone',
    'momentum', 'opportunities', 'opportunity', 'outpace', 'outpaced', 'outperform',
    'outperformed', 'outperforming', 'positive', 'positively', 'profit', 'profitability',
    'profitable', 'progress', 'rallied', 'rally', 'rebound', 'rebounded', 'record', 'recovery',
    'resilient', 'rewarding', 'rise', 'risen', 'rising', 'robust', 'soar', 'soared', 'spur',
    'stability', 'stable', 'strength', 'strengthen', 'strengthened', 'strong', 'stronger',
    'success', 'successful', 'successfully', 'surge', 'surged', 'surges', 'sustainable',
    'tailwind', 'tailwinds', 'thrive', 'thriving', 'top', 'upbeat', 'upgrade', 'upgraded',
    'upside', 'upturn', 'win', 'winning', 'won',
})

LM_UNCERTAINTY = frozenset({
    'ambiguity', 'ambiguous', 'anticipate', 'anticipated', 'approximate', 'approximately',
    'assume', 'assumption', 'contingency', 'contingent', 'depend', 'dependent', 'depending',
    'fluctuate', 'fluctuated', 'fluctuation', 'indefinite', 'indefinitely', 'likely',
    'possible', 'possibly', 'predict', 'predicted', 'random', 'risk', 'risks', 'risky',
    'rumor', 'rumors', 'rumoured', 'speculate', 'speculation', 'speculative', 'tentative',
    'uncertain', 'uncertainty', 'unclear', 'unconfirmed', 'unforeseen', 'unknown',
    'unpredictable', 'unproven', 'variability', 'volatile',
})

LM_LITIGIOUS = frozenset({
    'allegation', 'allegations', 'appeal', 'arbitration', 'attorney', 'complaint', 'counsel',
    'court', 'defendant', 'enforcement', 'fraud', 'illegal', 'illegally', 'indictment',
    'injunction', 'inquiry', 'investigation', 'judgement', 'judgment', 'jurisdiction',
    'lawsuit', 'legislation', 'litigation', 'penalty', 'plaintiff', 'probe', 'prosecute',
    'prosecution', 'regulator', 'regulators', 'regulatory', 'ruling', 'sebi', 'settlement',
    'statute', 'sue', 'sued', 'suit', 'summons', 'tribunal', 'verdict', 'violation',
    'violations',
})

LM_CONSTRAINING = frozenset({
    'bound', 'commit', 'commitment', 'compel', 'compelled', 'compulsory', 'condition',
    'conditional', 'constrain', 'constrained', 'covenant', 'mandate', 'mandated', 'mandatory',
    'obligate', 'obligated', 'obligation', 'prohibit', 'prohibited', 'require', 'required',
    'requirement', 'restrict', 'restricted', 'restriction',
})

NEGATORS = frozenset({
    "aren't", "can't", 'cannot', "couldn't", "didn't", "doesn't", "don't", "hadn't", "hasn't",
    "haven't", "isn't", 'lack', 'lacking', "n't", 'neither', 'never', 'no', 'nobody', 'none',
    'nor', 'not', 'nothing', "shouldn't", "wasn't", "weren't", 'without', "won't", "wouldn't",
})

NEGATION_WINDOW = 3   # tokens looked back from a polarity word for a negator

CLAUSE_BOUNDARY = re.compile(r"[,.;:!?]|(?:\bbut\b)|(?:\bhowever\b)")

LM_PHRASES_NEGATIVE = (
    'profit warning', 'guidance cut', 'cut guidance', 'cuts guidance', 'lowered guidance',
    'lowers guidance', 'slashed guidance', 'trimmed guidance', 'trims guidance',
    'earnings miss', 'missed estimates', 'misses estimates', 'missed expectations',
    'misses expectations', 'missed street estimates', 'job cuts', 'credit rating downgrade',
    'rating downgrade', '52-week low', '52 week low', 'all-time low', 'all time low',
    'record low', 'going concern',
)

LM_PHRASES_POSITIVE = (
    'cost cutting', 'cost cuts', 'cost reduction', 'share buyback', 'stock buyback',
    'buyback programme', 'buyback program', 'record high', 'all-time high', 'all time high',
    '52-week high', '52 week high', 'beat estimates', 'beats estimates', 'beat expectations',
    'beats expectations', 'beat street estimates', 'raised guidance', 'raises guidance',
    'upgraded guidance', 'dividend hike', 'hikes dividend', 'stake acquisition',
)
