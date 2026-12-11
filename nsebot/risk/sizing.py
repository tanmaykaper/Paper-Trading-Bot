"""Aggressive, evidence-weighted position sizing.

Two modes (SizingConfig.sizing_mode): 'risk' is the Kelly sizer below, used by
intraday; 'notional' sizes each position as a fixed share of equity with a
risk cap and an economic floor, used by swing — see SizingConfig for why.
The rest of this docstring describes the 'risk' mode.

    risk budget  = equity x clip(kelly_fraction x f*, floor, cap)
                          x regime size_mult x breaker size_mult
    shares       = risk budget / risk per share
    then clipped by every hard constraint, tightest wins:
        buying power   cash x leverage (CNC 1x, MIS up to 5x)
        concentration  max_position_pct of sleeve equity, in notional
        liquidity      max_adv_participation of median daily traded value
        heat           room left under the portfolio-wide open-risk cap

Kelly is computed on R-multiples: with win rate p and payoff b (average
winning R over average losing R), the growth-optimal fraction of capital to
RISK per trade is f* = p - (1-p)/b. Half-Kelly keeps roughly three quarters
of full-Kelly growth with a fraction of its drawdown — the aggressive end of
what survives an estimation error, which with tens of trades is large.

The estimate is Bayesian: a prior from the real-data research run on this
exact signal, counted as `prior_strength` trades, blended with the bot's own
closed trades. Ten trades barely move it; two hundred dominate it. If the
measured f* turns negative, the sizer drops to the floor and says so — it
never pretends an edge exists to justify a bigger bet.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..config import MAX_RISK_PCT
from ..costs import DEFAULT_CHARGES


def round_trip_cost(notional, slippage_bps=5.0, charges=DEFAULT_CHARGES):
    """Zerodha CNC charges for buying and selling `notional` (STT both legs,
    stamp, exchange, SEBI, GST, the DP charge) plus slippage on both legs."""
    return charges.cnc(notional, notional) + 2.0 * notional * float(slippage_bps) / 1e4


@dataclass
class EdgeEstimate:
    win_rate: float
    payoff: float
    kelly_full: float
    n_realised: int
    prior_weight: float          # share of the estimate still coming from the prior

    @property
    def edge_positive(self):
        return self.kelly_full > 0


def estimate_edge(cfg, realised_r=()):
    """Posterior win rate and payoff from the prior plus realised R-multiples."""
    r = np.asarray([x for x in realised_r if x is not None and np.isfinite(x)], dtype=float)
    n = len(r)
    n0 = max(int(cfg.prior_strength), 0)
    wins = float((r > 0).sum())
    p = (cfg.prior_win_rate * n0 + wins) / (n0 + n) if (n0 + n) else cfg.prior_win_rate

    payoff = cfg.prior_payoff
    if n >= 5 and (r > 0).any() and (r <= 0).any():
        avg_win, avg_loss = r[r > 0].mean(), abs(r[r <= 0].mean())
        if avg_loss > 1e-9:
            w = n / (n + n0) if (n + n0) else 1.0
            payoff = (1.0 - w) * cfg.prior_payoff + w * (avg_win / avg_loss)

    kelly = p - (1.0 - p) / payoff if payoff > 0 else -1.0
    return EdgeEstimate(round(p, 4), round(payoff, 3), round(kelly, 4), n,
                        round(n0 / (n0 + n), 3) if (n0 + n) else 1.0)


def risk_fraction(cfg, edge):
    """Fraction of equity to risk on the next trade, before regime/breaker scaling."""
    if not edge.edge_positive:
        return cfg.risk_floor_pct
    return float(np.clip(cfg.kelly_fraction * edge.kelly_full, cfg.risk_floor_pct, cfg.risk_cap_pct))


@dataclass
class SizeDecision:
    qty: int
    risk_rupees: float
    notional: float
    risk_pct: float
    binding: str                 # which constraint set the final size
    notes: str = ''

    @property
    def ok(self):
        return self.qty >= 1


def size_position(cfg, *, equity, cash, entry, stop, edge, regime_mult=1.0, breaker_mult=1.0,
                  median_turnover=None, heat_room=None, lot_size=1, governor_mult=1.0):
    """Shares to trade. Every input in rupees; `lot_size` rounds down to the
    exchange's market lot (1 for NSE cash equity). `governor_mult` comes from
    the RiskGovernor (1.0 normal, 0.5 recovery, 0 killed) and, like every
    other multiplier here, may only shrink a position."""
    risk_ps = abs(float(entry) - float(stop))
    if equity <= 0 or entry <= 0 or risk_ps <= 0:
        return SizeDecision(0, 0.0, 0.0, 0.0, 'invalid', 'non-positive equity, price or stop distance')
    mults = (float(regime_mult), float(breaker_mult), float(governor_mult))
    if any(not (0.0 <= m <= 1.0) for m in mults):
        raise ValueError(f'size multipliers must be in [0, 1] (no sizing up after losses): {mults}')

    scale = mults[0] * mults[1] * mults[2]
    mode = getattr(cfg, 'sizing_mode', 'risk')
    if mode == 'notional':
        caps = {'target notional': equity * cfg.target_notional_pct * scale / entry,
                'risk cap': equity * cfg.risk_cap_pct / risk_ps}
    elif mode == 'fixed_risk':
        base = float(cfg.base_risk_pct)
        if not (0.0 < base <= MAX_RISK_PCT):
            raise ValueError(f'base_risk_pct {base} outside (0, {MAX_RISK_PCT}]')
        caps = {'fixed risk': equity * base * scale / risk_ps}
    else:
        caps = {'kelly risk': equity * risk_fraction(cfg, edge) * scale / risk_ps}
    caps.update({'buying power': max(cash, 0.0) * cfg.leverage / entry,
                 'concentration': equity * cfg.max_position_pct / entry})
    if median_turnover and median_turnover > 0:
        caps['liquidity'] = median_turnover * cfg.max_adv_participation / entry
    if heat_room is not None:
        caps['portfolio heat'] = max(heat_room, 0.0) / risk_ps

    binding = min(caps, key=caps.get)
    lot = max(int(lot_size), 1)
    qty = int(math.floor(caps[binding] / lot)) * lot
    floor = float(getattr(cfg, 'min_notional_inr', 0.0) or 0.0)
    if floor and qty * entry < floor:
        lifted = _lift_to_floor(cfg, caps, equity, entry, floor, lot, scale)
        if lifted:
            qty, binding = lifted, 'minimum notional (lifted)'
        elif qty >= 1:
            # Skip, never shrink: below the floor the flat charges eat the edge.
            return SizeDecision(0, 0.0, 0.0, 0.0, 'below minimum notional',
                                f'₹{qty * entry:,.0f} < ₹{floor:,.0f} floor (binding: {binding})')
    max_cost_r = float(getattr(cfg, 'max_cost_r', 0.0) or 0.0)
    if mode == 'fixed_risk' and max_cost_r > 0 and qty >= 1:
        cost_r = round_trip_cost(qty * float(entry), cfg.cost_slippage_bps) / (qty * risk_ps)
        if cost_r > max_cost_r:
            # Skip, never shrink further: at this size charges eat the edge.
            return SizeDecision(0, 0.0, 0.0, 0.0, 'costs vs risk',
                                f'round trip {cost_r:.2f}R > {max_cost_r:.2f}R at ₹{qty * entry:,.0f} '
                                f'(binding: {binding})')
    note = ''
    if mode == 'risk' and not edge.edge_positive:
        note = f'measured edge negative (Kelly {edge.kelly_full:+.3f}) — floor size'
    return SizeDecision(qty, round(qty * risk_ps, 2), round(qty * entry, 2),
                        round(qty * risk_ps / equity, 5), binding, note)


def _lift_to_floor(cfg, caps, equity, entry, floor, lot, scale):
    """Shares that reach the floor when the TARGET itself has fallen below it.

    At 20% notional the ₹8k floor binds once equity is under ₹40k. Without
    this, every later signal is skipped and the book never trades again — a
    silent freeze (docs/RESEARCH.md, round 5). Instead the position is raised
    to the floor, as long as every other cap (risk cap, buying power,
    concentration, liquidity, heat) still allows it. Applies only to that
    case: integer-share rounding at normal equity, or a deliberate size
    reduction (scale < 1), still skips as before.
    """
    if not getattr(cfg, 'lift_to_floor', False) or getattr(cfg, 'sizing_mode', 'risk') != 'notional':
        return 0
    if scale < 1.0 or equity * cfg.target_notional_pct >= floor:
        return 0
    need = int(math.ceil(floor / entry / lot)) * lot
    room = min(v for k, v in caps.items() if k != 'target notional')
    return need if need <= room else 0
