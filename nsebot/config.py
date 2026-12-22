"""Every tunable in one place.

Dataclasses rather than scattered module constants, so a backtest can run two
configurations side by side and the live runner can log the exact settings it
traded with. Defaults are the deployed values.
"""

from dataclasses import dataclass, field, asdict
from datetime import time


@dataclass
class SwingSignalConfig:
    """CNC momentum continuation on daily bars.

    Five checks, not twenty-seven: liquidity, trend, trigger, extension, rank.
    """
    min_bars: int = 130
    min_price: float = 50.0
    min_turnover_inr: float = 5.0e7          # ₹5 cr median daily value
    ema_fast: int = 20
    ema_slow: int = 50
    breakout_lookback: int = 20              # close above the prior 20-session closing high
    breakout_rvol: float = 1.5               # ...on 1.5x average volume
    thrust_rvol: float = 1.2                 # continuation bar: takes out yesterday's high
    thrust_min_clv: float = 0.40             # ...closing in the top 30% of its range
    thrust_near_high_pct: float = 0.05       # ...within 5% of the 20-session high
    max_extension_atr: float = 3.0           # skip blow-off bars this far above EMA-20
    max_day_return: float = 0.08             # skip +8% days (circuit chasing, exhaustion)
    rs_lookback: int = 63                    # ~3 months of relative strength
    rs_weight: float = 0.7                   # rank = 0.7 RS percentile + 0.3 rvol percentile
    atr_period: int = 14
    stop_atr_mult: float = 2.5               # initial stop distance suggestion
    min_stop_pct: float = 0.025
    max_stop_pct: float = 0.10


@dataclass
class ReversionSignalConfig:
    """CNC short-term mean reversion inside a long-term uptrend.

    The only variant that passed the pre-registered out-of-sample test
    (docs/RESEARCH.md, S4b): IS +1.53%/trade (t 6.5, n 597), OOS +0.69%/trade
    (t 1.8, n 168), net of Zerodha CNC costs. Every number below is the
    value that was tested; changing one invalidates that evidence.
    """
    min_bars: int = 200
    min_price: float = 50.0
    min_turnover_inr: float = 5.0e7          # ₹5 cr median daily value
    trend_ema: int = 200                     # long-term uptrend: close above EMA-200
    drop_lookback: int = 3                   # ...that has just fallen
    drop_pct: float = 0.08                   # ...8% or more in 3 sessions
    atr_period: int = 14
    stop_atr_mult: float = 3.0               # wide stop: reversion needs room to work
    exit_ema: int = 5                        # take the bounce: first close above EMA-5
    max_hold_bars: int = 7


@dataclass
class PullbackSignalConfig:
    """S5 — CNC pullback-reversal inside a long-term uptrend (Dec 2026).

    The swing sleeve's revival design: trend, a recent sharp pullback, then a
    reversal bar on expanding volume, held 2-10 sessions under an ATR stop,
    a breakeven + chandelier profit lock and a dead-trade exit. Every value
    below was fixed BEFORE any result on it was seen (pre-registered in
    nsebot/research/swing_wf.py) and is taken from a value this repository
    already used for a related rule, not fitted:

      trend_ema, drop_lookback, drop_pct   S4b's (ReversionSignalConfig)
      trigger_rvol, stop_atr_mult,
      min/max_stop_pct                      the breakout engine's (SwingSignalConfig)
      strong_rvol                           the breakout engine's breakout_rvol
      setup_window                          one trading week

    Changing one invalidates the walk-forward evidence for this design.
    """
    min_bars: int = 200
    min_price: float = 50.0
    min_turnover_inr: float = 5.0e7          # ₹5 cr median daily value
    trend_ema: int = 200                     # long-term uptrend: close > EMA-200
    mid_ema: int = 50                        # quality point: EMA-50 > EMA-200
    drop_lookback: int = 3                   # pullback: a 3-session fall...
    drop_pct: float = 0.08                   # ...of 8% or more...
    setup_window: int = 5                    # ...completed within the last 5 sessions
    trigger_rvol: float = 1.2                # trigger: close > yesterday's high on >= 1.2x volume
    rvol_window: int = 20
    strong_rvol: float = 1.5                 # quality point: volume expansion >= 1.5x
    strong_clv: float = 0.5                  # quality point: closed in the top quarter of its range
    atr_period: int = 14
    stop_atr_mult: float = 2.5               # initial stop: 2.5 x ATR(14) below the signal close...
    min_stop_pct: float = 0.025              # ...never closer than 2.5%...
    max_stop_pct: float = 0.10               # ...nor further than 10%


@dataclass
class LeaderSignalConfig:
    """L1 — buy a momentum leader's pullback to its EMA-20 (Dec 2026).

    Chosen by the swing lab's selection rule on discovery data only (Jul
    2017 - Jun 2022, nsebot/research/swing_lab2.py, design 'LPB HOLD 30 F1'),
    after S5 failed. The lab measured why short swings lose here: a CNC round
    trip costs ~0.5% (STT on both legs + the ₹15 DP charge) while the 10-day
    drift after any trigger tested is under that, except in momentum leaders.
    So L1 trades with the leaders' drift and holds long enough to collect it:

      1 LIQUID     price >= ₹50, 20-session median traded value >= ₹5 cr,
                   >= 200 bars of history (the research panel's definition)
      2 LEADER     12-1 momentum (close 21 sessions ago / close 252 sessions
                   ago - 1) in the top 10% of every liquid NSE stock that day
      3 PULLBACK   today's low touched EMA-20 and the close is back above it,
                   and above EMA-50
      4 MARKET     an equal-weight index of the liquid stocks closes above its
                   50-session average (no new entries in a falling market)
      STOP         2.5 x ATR(14) under the close, kept between 2.5% and 10%
      EXIT         the stop, or 30 sessions — no trail, no profit target
      RANK         by 12-1 momentum, strongest first
      QUALITY      for the conviction tier: EMA-50 > EMA-200 · top 5% by
                   momentum · close in the top quarter of the bar's range

    Every number is one the lab fixed before seeing a result for it: the
    liquidity screen, the 12-1 score and its top decile are momentum B4's;
    the stop is S5's; 30 sessions was one of four pre-set holds (10/15/20/30).
    Changing one invalidates the evidence for this design.
    """
    min_bars: int = 200
    min_price: float = 50.0
    min_turnover_inr: float = 5.0e7
    mom_skip: int = 21
    mom_lookback: int = 252
    leader_frac: float = 0.10                # top 10% by 12-1 momentum
    top_frac: float = 0.05                   # quality point: top 5%
    pullback_ema: int = 20
    mid_ema: int = 50
    trend_ema: int = 200
    market_sma: int = 50                     # equal-weight market above its 50-session average
    market_clip: float = 0.25                # one stock's daily return counts at most +/-25% in it
    min_scored: int = 200                    # fewer ranked stocks than this on a day: a data fault, no signals
    atr_period: int = 14
    stop_atr_mult: float = 2.5
    min_stop_pct: float = 0.025
    max_stop_pct: float = 0.10
    strong_clv: float = 0.5


@dataclass
class EarningsSignalConfig:
    """E1 — buy a momentum leader the session after its results drew a
    strong reaction, and hold it through the noise (Dec 2026).

    The earnings book of research round 18 (nsebot/research/earnings_book.py),
    selected on Jul 2017 - Jun 2022 only. Post-results drift itself passed a
    pre-registered confirmation on Jul 2022 - Dec 2026 (earnings_confirm.py);
    this trading design did NOT pass its clean check on Jun 2014 - Jun 2017
    (-0.67% a trade on 55 trades), so it runs on paper only:

      1 DATED      every NSE results filing (to the second it was
                   disseminated) and results board meeting, from NSE's own
                   API. Day 0 is the dissemination session, or the next one
                   for a filing at or after 15:30 IST; a board meeting counts
                   only when no filing lies within 20 days; one event per
                   company per 20 days (research/earnings_lab.py's rules,
                   imported, not copied)
      2 REACTION   EAR = the stock's return over day 0 and day 1 minus the
                   equal-weight market's (close of day -1 to close of day 1)
                   >= +4%
      3 LIQUID     price >= ₹50, 20-session median traded value >= ₹5 cr,
                   >= 200 bars (the research panel's definition)
      4 LEADER     12-1 momentum in the top 30% of liquid NSE stocks on day 1
      SIGNAL       at day 1's close; the buy fills at day 2's open
      STOP         15% under day 1's close, fixed — wide enough that
                   results-week noise rarely reaches it (round 17's tight
                   stop closed 54% of trades before the drift arrived)
      EXIT         the stop, or 40 sessions; no trail, no target
      RANK         by EAR, strongest first. No market filter.
      QUALITY      conviction tier points (they filter only, in recovery
                   mode): EAR >= 8% · 12-1 momentum in the top 10% ·
                   EMA-50 above EMA-200

    Changing a number invalidates the evidence for this design.
    """
    theta: float = 0.04
    leader_frac: float = 0.30
    stop_pct: float = 0.15
    min_bars: int = 200
    min_price: float = 50.0
    min_turnover_inr: float = 5.0e7
    mom_skip: int = 21
    mom_lookback: int = 252
    market_clip: float = 0.25
    min_scored: int = 200                    # fewer ranked stocks than this on a day: a data fault, no signals
    atr_period: int = 14
    mid_ema: int = 50
    trend_ema: int = 200
    strong_ear: float = 0.08                 # quality point
    top_frac: float = 0.10                   # quality point


@dataclass
class SentimentConfig:
    """News sentiment: a confluence and veto input, never a trigger or a size.

    The provider returns a SentimentReading (score, confidence, veto flag,
    status) and nothing else; conviction tiers are computed from it by
    deterministic code (nsebot/risk/conviction.py). Any failure — timeout,
    rate limit, parse error, no news — is a NEUTRAL reading: no boost, no
    penalty, no veto, never an exception into the engine.
    """
    enabled: bool = True
    lookback_days: int = 5                   # headlines older than this are ignored
    half_life_days: float = 2.0              # recency decay (legacy engine's value)
    shrinkage_k: float = 3.0                 # n/(n+k) shrinkage toward neutral (legacy value)
    request_timeout_s: float = 6.0           # per HTTP request
    run_budget_s: float = 90.0               # all sentiment work in one run; the rest go neutral
    max_symbols: int = 15                    # candidates + holdings scored per run
    # Hard veto (absolute thresholds, legacy engine's values): any one is enough.
    veto_tone: float = -0.35                 # shrunk tone at or below this...
    veto_min_confidence: float = 0.35        # ...with at least this confidence
    veto_min_litigious: int = 2              # or >= 2 recent litigious/regulatory headlines
    veto_min_negative: int = 3               # or >= 3 recent strongly negative headlines
    veto_recency_days: float = 3.0           # "recent" for the counts above
    # Confluence: a reading moves the technical grade one notch, never more.
    confirm_min_score: float = 0.10          # >= this tone with enough confidence: one notch up
    adverse_max_score: float = -0.10         # <= this tone with enough confidence: one notch down
    min_confidence: float = 0.35             # confidence needed for either nudge


@dataclass
class GovernorConfig:
    """Book-level capital preservation (nsebot/risk/governor.py).

    Absolute rupee levels against the money put in, not a trailing peak:
      NORMAL    equity >= floor
      RECOVERY  equity < floor: per-trade risk x recovery_risk_mult, A+
                setups only, tighter trails, for at most recovery_cycles
                completed cycles of cycle_sessions sessions each
      KILLED    still below the floor when the window runs out, or equity
                <= hard floor at any time: no new entries in the sleeves
                listed in kill_halts; exits keep running; latched until a
                human deletes the latch file
    cycle_sessions = 5 is the momentum book's rebalance period, so 3 cycles
    is 15 sessions (three trading weeks).
    """
    initial_capital: float = 150_000.0
    floor_capital: float = 140_000.0
    hard_floor_capital: float = 132_000.0    # -12% from the money put in
    cycle_sessions: int = 5
    recovery_cycles: int = 3
    recovery_risk_mult: float = 0.5          # never above 1: losses cut risk, never raise it
    normal_min_tier: str = 'B'
    recovery_min_tier: str = 'A+'
    whipsaw_sessions: int = 5                # a re-breach this soon after recovering continues
                                             # the old window instead of opening a fresh one
    # Which sleeves a kill stops opening positions. Swing only (owner's
    # decision, 11 Dec 2026): halting momentum buys too turned its ordinary
    # 30-50% drawdowns into permanent halts — over 2018-26 a governed book
    # ended at Rs 1.34L against Rs 10.3L (docs/SWING_REVIVAL.md section 4).
    # Momentum keeps its own 55% drawdown latch. Add 'momentum' to opt in.
    kill_halts: tuple = ('swing',)
    latch_file: str = 'GOVERNOR_KILLED'

    def __post_init__(self):
        if not (0 < self.hard_floor_capital < self.floor_capital <= self.initial_capital):
            raise ValueError('governor levels must satisfy 0 < hard floor < floor <= initial capital')
        if not (0.0 < self.recovery_risk_mult <= 1.0):
            raise ValueError('recovery_risk_mult must be in (0, 1]: a drawdown may only cut risk')
        if self.cycle_sessions < 1 or self.recovery_cycles < 1:
            raise ValueError('cycle_sessions and recovery_cycles must be >= 1')


@dataclass
class MomentumConfig:
    """CNC cross-sectional momentum over every NSE-listed stock: B4's ranking
    and rank-30 exit, held as 15 names since Dec 2026 (10 before).

    B4 is the only design to pass the pre-registered test on a symbol list
    without hindsight (docs/RESEARCH.md, round 6). Fifteen names is the
    owner's choice after a POST-HOC study (round 19, docs/REVIEW_2026-12.md
    section 3): 2010-26 after 30 bps slippage and tax, 24.3% a year against
    21.2% for 10 names, worst fall 57% against 62%. The gain comes from 2018
    on; 2010-18 was about level. Every number below is the value tested.
    """
    top_n: int = 15                          # equal-weight slots
    band_mult: int = 2                       # keep a holding until it leaves the top band_mult x top_n
    # Buy only names inside that band, and only while cash covers this share
    # of a full slot. Without it a book with an empty slot and little cash
    # walks down the whole list to whatever one share it can afford, pays the
    # ₹15 DP charge to sell it a week later, and calls the slot full. Tested
    # with the 15 names: returns level within noise, tiny or out-of-band buys
    # 10% -> 1% (round 19). 0 is the original B4 rule: any rank, any size.
    min_slot: float = 0.5
    rebalance_every: int = 5                 # sessions between rebalances
    lookback: int = 252                      # 12-1 momentum: close `skip` sessions ago over close
    skip: int = 21                           # ...`lookback` sessions ago, minus one
    min_turnover_inr: float = 5.0e7          # 20-session median traded value, on the decision date
    turnover_window: int = 20
    min_price: float = 50.0
    min_history_bars: int = 60               # shorter histories are ignored entirely (as tested)
    series: tuple = ('EQ', 'BE', 'BZ')       # NSE main board; SME platforms (SM, ST) excluded
    min_resolved: float = 0.70               # share of listed symbols that must return data to rebalance
    list_max_age_days: int = 30              # use the cached NSE list for at most this long
    # V4 buy filter (docs/DIAGNOSIS.md §2.4): no new buy of a stock that gained
    # `max_jump` or more in one session within the last `jump_window` sessions;
    # holdings are never sold for it. OFF: the pre-registered growth study
    # (docs/RESEARCH.md, round 10) kept B4 because V4 beat it at only 2 of 5
    # rebalance phases on the untouched window, though it led over 2018-26.
    # Set 0.15 to turn it on; re-run study=growth first.
    max_jump: float = 0.0
    jump_window: int = 63


@dataclass
class IntradaySignalConfig:
    """MIS opening-range breakout, confirmed by VWAP and volume. Long and short."""
    interval_minutes: int = 5
    session_open: time = time(9, 15)
    opening_range_end: time = time(9, 30)    # first 15 minutes define the range
    entry_start: time = time(9, 30)
    entry_end: time = time(13, 30)           # late breakouts have no session left to run
    min_price: float = 100.0
    min_turnover_inr: float = 5.0e8          # ₹50 cr median daily value
    min_or_pct: float = 0.003                # range narrower than 0.3% is noise
    max_or_pct: float = 0.030                # wider than 3% makes the stop unaffordable
    in_play_rvol: float = 1.5                # opening-range volume vs its own recent norm
    bar_rvol: float = 1.3                    # breakout bar volume vs the typical bar
    min_abs_clv: float = 0.30                # breakout bar must close on the right side
    or_volume_share_fallback: float = 0.12   # share of daily volume NSE trades in 15 min
    allow_shorts: bool = True                # MIS shorts are legal intraday on NSE
    align_with_index: bool = True            # longs only above index VWAP, shorts below
    min_stop_pct: float = 0.003
    max_stop_pct: float = 0.015


@dataclass
class RegimeConfig:
    """One dial, never an off switch. Weak tape = smaller and fewer, not zero."""
    ema_period: int = 50
    breadth_ema: int = 50
    size_floor: float = 0.5                  # weakest tape still trades at half size
    size_ceiling: float = 1.0
    entries_floor: int = 1                   # new swing entries/day in the weakest tape
    entries_ceiling: int = 4


@dataclass
class SizingConfig:
    """Two sizing modes, chosen per sleeve on evidence.

    'risk'      fractional Kelly on R-multiples, shrunk toward a measured prior:
                risk_pct = clip(kelly_fraction x f*, floor, cap) x regime x breaker.
                Used by intraday (MIS has no flat DP charge, so small sizes are
                still economic).
    'notional'  each position is target_notional_pct of equity, capped so its
                risk never exceeds risk_cap_pct; a trade that cannot reach
                min_notional_inr is SKIPPED, never shrunk. Used by swing: the
                full-engine backtest showed Kelly-on-net-R with 3xATR stops
                shrinking CNC positions to ~₹3k, where the ₹15 DP charge + STT
                cost ~1%/trade and the feedback loop pinned size at the floor
                (docs/RESEARCH.md, round 3). Kelly is still computed and reported
                for swing — as a monitor, not a size input.
    """
    prior_win_rate: float
    prior_payoff: float                      # avg winning R / avg losing R
    prior_strength: int = 40                 # prior counts as this many trades
    kelly_fraction: float = 0.5              # half-Kelly: ~75% of full-Kelly growth, far less ruin
    risk_floor_pct: float = 0.005            # never risk less than this while trading at all
    risk_cap_pct: float = 0.03               # never more than this on one idea
    max_positions: int = 5
    max_position_pct: float = 0.40           # notional cap per name, share of sleeve equity
    leverage: float = 1.0                    # buying power multiple (MIS margin)
    max_adv_participation: float = 0.01      # notional <= 1% of median daily traded value
    max_portfolio_heat_pct: float = 0.12     # sum of open risk across positions
    max_per_sector: int = 2
    sizing_mode: str = 'risk'                # 'risk' (Kelly) | 'notional' | 'fixed_risk'
    base_risk_pct: float = 0.010             # fixed_risk mode: share of equity risked per trade
                                             # before governor / breaker multipliers (<= 1.5%)
    max_cost_r: float = 0.0                  # fixed_risk mode: skip a trade whose round-trip costs
                                             # exceed this many R (0 = no check)
    cost_slippage_bps: float = 5.0           # ...slippage per leg assumed in that estimate
    target_notional_pct: float = 0.20        # notional mode: share of equity per position
    min_notional_inr: float = 0.0            # skip (never shrink) below this; 0 = no floor
    lift_to_floor: bool = False              # notional mode: when equity x target_notional_pct has
                                             # fallen below the floor, size UP to the floor if every
                                             # other cap allows — else the book freezes for good
    use_regime_size: bool = True             # let the regime dial scale size (else only entry count)
    use_regime_entries: bool = True          # let the regime dial cap new entries a day (1-4)
    own_sector_unmapped: bool = False        # a name outside the sector map is its own sector
                                             # (else every such name shares 'OTHER')
    edge_warn_min_trades: int = 60           # warn when realised Kelly < 0 after this many trades


@dataclass
class ExitConfig:
    breakeven_at_r: float = 1.0              # move stop to entry (+costs) once +1R
    trail_atr_mult: float = 3.0              # chandelier distance from the best price since entry
    trail_tight_after_r: float = 3.0         # ...tightened once the trade is this far in profit
    trail_tight_atr_mult: float = 2.0
    stagnation_bars: int = 0                 # exit if still below stagnation_min_r after N bars (0 = off)
    stagnation_min_r: float = 0.5
    max_hold_bars: int = 0                   # hard time stop (0 = off)
    exit_above_ema: int = 0                  # mean-reversion target: first close above EMA-n (0 = off)
    square_off: time = None                  # MIS: flatten at this time, no exceptions


@dataclass
class BreakerConfig:
    max_consecutive_losses: int = 3          # halt new entries after this many losses in a row (0 = off)
    loss_cooldown_sessions: int = 1          # ...for this many sessions (intraday: rest of day)
    resume_size_mult: float = 0.5            # then trade at reduced size until the next winner...
    reduced_max_sessions: int = 5            # ...or this many sessions, whichever comes first — a
                                             # reduced mode that only a win can clear deadlocks the
                                             # moment reduced size falls below the economic floor
    daily_loss_limit_pct: float = 0.03       # realised + open P&L today vs sleeve equity (0 = off)
    max_drawdown_pct: float = 0.25           # from peak: halt ALL entries until a human resets
    drawdown_resume_sessions: int = 0        # ...or for this many sessions, then resume with the
                                             # drawdown restarted (0 = only a human resets it)
    max_trades_per_day: int = 0              # 0 = no cap
    kill_switch_file: str = 'STOP_TRADING'


def swing_sizing():
    # Candidate C1 from the backtest attribution (docs/RESEARCH.md, round 3):
    # 20% of equity per position (~₹10k on ₹50k), skip below ₹8k, risk capped
    # at 3% of equity, 5 slots, 2 per sector; heat cap = 5 x 3% so the per-trade
    # cap is what binds. The regime dial limits entry COUNT only. Kelly prior
    # (S4b out-of-sample: 64% win, payoff 0.89) feeds the edge monitor.
    # Below ₹40k equity 20% < ₹8k: positions are lifted to ₹8k while the caps
    # allow, instead of skipping every signal forever (round 5 found that freeze).
    return SizingConfig(prior_win_rate=0.64, prior_payoff=0.89, kelly_fraction=0.5,
                        risk_floor_pct=0.0075, risk_cap_pct=0.03, max_positions=5,
                        max_position_pct=0.40, leverage=1.0, max_portfolio_heat_pct=0.15,
                        max_per_sector=2, sizing_mode='notional', target_notional_pct=0.20,
                        min_notional_inr=8_000.0, lift_to_floor=True, use_regime_size=False)


def intraday_sizing():
    # Zerodha MIS on NSE equity: up to 5x intraday leverage (20% margin) on
    # most liquid names. The cap stack below decides how much of it is used.
    # No intraday variant passed out-of-sample (all net-negative after MIS
    # costs, n <= 31 on Yahoo's 59-day window), so the prior is set to that
    # measurement: Kelly < 0 -> the sizer trades the floor until the bot's
    # own trades prove an edge. Aggression is earned, not assumed.
    return SizingConfig(prior_win_rate=0.45, prior_payoff=1.10, kelly_fraction=0.5,
                        risk_floor_pct=0.005, risk_cap_pct=0.02, max_positions=3,
                        max_position_pct=2.50, leverage=5.0, max_portfolio_heat_pct=0.05,
                        max_per_sector=1, max_adv_participation=0.005)


def swing_exits():
    # Exactly the exit the accepted S4b variant was tested with: stop at
    # 3 x ATR, first close above EMA-5, or 7 sessions. No trail, no
    # breakeven — a reversion trade rarely reaches +1R before its target, and
    # a trail the research never ran would be an untested change.
    return ExitConfig(breakeven_at_r=1e9, trail_atr_mult=3.0, trail_tight_after_r=1e9,
                      trail_tight_atr_mult=2.0, stagnation_bars=0, max_hold_bars=7,
                      exit_above_ema=5)


def momentum_exits():
    # Trend-following exits (chandelier trail, stagnation, 40-bar cap). Kept for
    # momentum research variants; not used by the live swing strategy.
    return ExitConfig(breakeven_at_r=1.0, trail_atr_mult=3.0, trail_tight_after_r=3.0,
                      trail_tight_atr_mult=2.0, stagnation_bars=10, stagnation_min_r=0.5,
                      max_hold_bars=40)


def intraday_exits():
    return ExitConfig(breakeven_at_r=1.0, trail_atr_mult=2.0, trail_tight_after_r=2.0,
                      trail_tight_atr_mult=1.2, square_off=time(15, 10))


def swing_breakers():
    # No loss-streak breaker on swing: dip-reversion losses cluster in sell-offs,
    # immediately before the strongest rebounds, so a streak halt skips the
    # trades that pay — and its reduced-size mode deadlocked the book in the
    # backtest. Daily loss limit, 25% drawdown latch and kill switch remain.
    return BreakerConfig(max_consecutive_losses=0, daily_loss_limit_pct=0.05,
                         max_drawdown_pct=0.25)


def momentum_breakers():
    # The 25% latch the dip sleeve uses would halt momentum in an ordinary bad
    # year, so this sleeve has its own at 55%. That is NOT out of reach: on
    # the prices and turnover visible at the time, this 15-name book fell 55%
    # in 2 of 15 backtests at 5 bps slippage and 9 of 15 at 30 bps, all near
    # the low of Mar 2020 (the 10-name book: 12 and 13). A latch nobody lifted
    # then kept 11-18% of the wealth of the same book without one; lifted
    # after 21 sessions, 95-104%. So it stops buying for 21 sessions and then
    # lifts itself, with the drawdown restarted (docs/REVIEW_2026-12.md
    # section 2). No loss-streak breaker, daily loss limit or trade cap: none
    # was in the tested rules, and a weekly list does not need them.
    return BreakerConfig(max_consecutive_losses=0, daily_loss_limit_pct=0.0,
                         max_drawdown_pct=0.55, drawdown_resume_sessions=21, max_trades_per_day=0)


def intraday_breakers():
    # 3 losses: done for the day; the next session trades at half size until a
    # winner, and reduced size clears on its own after that session regardless.
    return BreakerConfig(max_consecutive_losses=3, loss_cooldown_sessions=1,
                         daily_loss_limit_pct=0.03, max_drawdown_pct=0.25,
                         max_trades_per_day=6, reduced_max_sessions=2)


MAX_RISK_PCT = 0.015                         # no sizing mode may risk more than 1.5% of equity


def swing_pullback_sizing():
    # S5: fixed fractional risk. 1.0% of sleeve equity per trade (the low end
    # of the 1.0-1.5% band), scaled down — never up — by the governor and the
    # loss-streak breaker. 5 slots, 2 per sector, total open risk 5% (= 5 x
    # 1%), at most 30% of the sleeve in one name, 1% of the stock's daily
    # value. No rupee floor: a trade whose round-trip charges and slippage
    # would exceed 0.15R is skipped instead (the dead intraday sleeve paid
    # 0.19R a trade; costs must stay well under that). Kelly is still reported
    # as an edge monitor, never used for size.
    return SizingConfig(prior_win_rate=0.64, prior_payoff=0.89, kelly_fraction=0.5,
                        risk_floor_pct=0.0, risk_cap_pct=MAX_RISK_PCT, max_positions=5,
                        max_position_pct=0.30, leverage=1.0, max_portfolio_heat_pct=0.05,
                        max_per_sector=2, sizing_mode='fixed_risk', base_risk_pct=0.010,
                        max_cost_r=0.15, cost_slippage_bps=5.0, min_notional_inr=0.0,
                        lift_to_floor=False, use_regime_size=False)


def swing_pullback_exits():
    # S5 exits, pre-registered: the 2.5 x ATR initial stop comes with the
    # signal; breakeven (after costs) once +1R; then a chandelier 3 x ATR from
    # the best high, 2 x ATR once +2R (a profit lock); a dead trade still
    # under +0.5R after 5 sessions is closed; nothing is held past 10.
    return ExitConfig(breakeven_at_r=1.0, trail_atr_mult=3.0, trail_tight_after_r=2.0,
                      trail_tight_atr_mult=2.0, stagnation_bars=5, stagnation_min_r=0.5,
                      max_hold_bars=10, exit_above_ema=0)


def tightened(exits, atr_factor=2.0 / 3.0, r_factor=0.5):
    """The same exits, tighter: every chandelier distance (in ATR) scaled by
    `atr_factor` and every profit trigger (in R) by `r_factor`. S5 becomes
    breakeven at +0.5R, trail 2 x ATR, 1.33 x ATR once +1R. Used in governor
    recovery mode and on a held name with adverse news. The exit engine only
    ever ratchets a stop toward the trade, so switching can never loosen one."""
    if not (0.0 < atr_factor <= 1.0 and 0.0 < r_factor <= 1.0):
        raise ValueError('tightening factors must be in (0, 1]')
    from dataclasses import replace
    return replace(exits, breakeven_at_r=exits.breakeven_at_r * r_factor,
                   trail_atr_mult=exits.trail_atr_mult * atr_factor,
                   trail_tight_after_r=exits.trail_tight_after_r * r_factor,
                   trail_tight_atr_mult=exits.trail_tight_atr_mult * atr_factor)


def swing_pullback_breakers():
    # Rule: a losing streak may only reduce risk. 3 losses in a row halve the
    # size until the next winner or 5 sessions, whichever comes first (the
    # clock expiry is what keeps this from deadlocking the book, RESEARCH
    # round 3). No cooldown halt. Daily loss limit 5%, 25% sleeve drawdown
    # latch and the kill file stay as before.
    return BreakerConfig(max_consecutive_losses=3, loss_cooldown_sessions=0, resume_size_mult=0.5,
                         reduced_max_sessions=5, daily_loss_limit_pct=0.05, max_drawdown_pct=0.25)


def swing_leader_sizing():
    # L1: the lab's sizing — 1.0% of sleeve equity at risk per trade, 5 slots,
    # at most 30% of the sleeve in one name, the 0.15R cost gate — inside the
    # same cap stack as S5 (5% total open risk, 1% of a stock's daily value).
    # Two differences from S5: the regime dial does not cap new entries (the
    # market filter is L1's regime rule, and the lab filled free slots), and
    # names outside the 260-name sector map count as their own sector, so the
    # two-per-sector cap still means something across the whole NSE list.
    from dataclasses import replace
    return replace(swing_pullback_sizing(), use_regime_entries=False, own_sector_unmapped=True)


def swing_leader_exits():
    # L1 exits, as selected: the 2.5 x ATR stop that comes with the signal,
    # or 30 sessions. No breakeven, no trail, no stagnation exit — the lab
    # found every one of them cut the leaders' drift short (trail-exit
    # returns stayed flat as holds lengthened; time-exit returns rose).
    return ExitConfig(breakeven_at_r=1e9, trail_atr_mult=3.0, trail_tight_after_r=1e9,
                      trail_tight_atr_mult=2.0, stagnation_bars=0, max_hold_bars=30, exit_above_ema=0)


def swing_leader_tight_exits():
    # Recovery mode and adverse news on a holding: L1 has no trail to
    # tighten, so it gains one — breakeven (after costs) once +1R, then a
    # chandelier 3 x ATR from the best high, 2 x ATR once +2R; still out by
    # 30 sessions. S5's profit lock, never looser than the normal exits.
    return ExitConfig(breakeven_at_r=1.0, trail_atr_mult=3.0, trail_tight_after_r=2.0,
                      trail_tight_atr_mult=2.0, stagnation_bars=0, max_hold_bars=30, exit_above_ema=0)


def swing_earnings_sizing():
    # E1: the earnings book's sizing — 1.5% of sleeve equity at risk per
    # position (the owner's cap), at most a tenth of the sleeve in one name,
    # 10 slots, the 0.15R cost gate. With the 15% stop the tenth binds, so
    # each position risks 1.5%. Total open risk is therefore capped at 15%
    # (10 x 1.5%). No sector cap and no regime dial, as tested (names outside
    # the sector map are their own sector, so the cap of 10 never binds).
    from dataclasses import replace
    return replace(swing_pullback_sizing(), prior_win_rate=0.52, prior_payoff=1.48, max_positions=10,
                   max_position_pct=0.10, base_risk_pct=MAX_RISK_PCT, max_portfolio_heat_pct=0.15,
                   max_per_sector=10, use_regime_entries=False, own_sector_unmapped=True)


def swing_earnings_exits():
    # E1 exits, as selected: the fixed 15% stop that comes with the signal,
    # or 40 sessions. No breakeven, no trail, no stagnation exit.
    return ExitConfig(breakeven_at_r=1e9, trail_atr_mult=3.0, trail_tight_after_r=1e9,
                      trail_tight_atr_mult=2.0, stagnation_bars=0, max_hold_bars=40, exit_above_ema=0)


def swing_earnings_tight_exits():
    # Recovery mode and adverse news on a holding: breakeven (after costs)
    # once +1R, then a chandelier 3 x ATR, 2 x ATR once +2R; still out by
    # 40 sessions. Never looser than the normal exits.
    return ExitConfig(breakeven_at_r=1.0, trail_atr_mult=3.0, trail_tight_after_r=2.0,
                      trail_tight_atr_mult=2.0, stagnation_bars=0, max_hold_bars=40, exit_above_ema=0)


@dataclass
class BotConfig:
    swing: SwingSignalConfig = field(default_factory=SwingSignalConfig)
    reversion: ReversionSignalConfig = field(default_factory=ReversionSignalConfig)
    pullback: PullbackSignalConfig = field(default_factory=PullbackSignalConfig)
    leader: LeaderSignalConfig = field(default_factory=LeaderSignalConfig)
    earnings: EarningsSignalConfig = field(default_factory=EarningsSignalConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    governor: GovernorConfig = field(default_factory=GovernorConfig)
    swing_strategy: str = 'reversion'        # 'reversion' (S4b) | 'pullback' (S5) | 'leader' (L1) | 'earnings' (E1)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    intraday: IntradaySignalConfig = field(default_factory=IntradaySignalConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    swing_sizing: SizingConfig = field(default_factory=swing_sizing)
    intraday_sizing: SizingConfig = field(default_factory=intraday_sizing)
    swing_exits: ExitConfig = field(default_factory=swing_exits)
    swing_tight_exits: ExitConfig = None     # recovery / adverse-news exits; None = tightened(swing_exits)
    intraday_exits: ExitConfig = field(default_factory=intraday_exits)
    swing_breakers: BreakerConfig = field(default_factory=swing_breakers)
    intraday_breakers: BreakerConfig = field(default_factory=intraday_breakers)
    momentum_breakers: BreakerConfig = field(default_factory=momentum_breakers)

    def to_dict(self):
        return asdict(self)


def swing_pullback_config(base=None):
    """The swing sleeve as it runs from Dec 2026: S5 pullback-reversal with
    fixed-fractional sizing, trailing exits and the loss-streak de-risk.
    BotConfig()'s own swing defaults stay S4b's, the values research rounds
    2-5 measured, so those results remain reproducible."""
    from dataclasses import replace
    return replace(base or BotConfig(), swing_strategy='pullback', swing_sizing=swing_pullback_sizing(),
                   swing_exits=swing_pullback_exits(), swing_breakers=swing_pullback_breakers())


def swing_leader_config(base=None):
    """The swing sleeve as L1, the leader pullback (see LeaderSignalConfig).
    Breakers are S5's: a 3-loss streak halves size, a 5% daily loss stops the
    day, a 25% sleeve drawdown latches for a human."""
    from dataclasses import replace
    return replace(base or BotConfig(), swing_strategy='leader', swing_sizing=swing_leader_sizing(),
                   swing_exits=swing_leader_exits(), swing_tight_exits=swing_leader_tight_exits(),
                   swing_breakers=swing_pullback_breakers())


def swing_earnings_config(base=None):
    """The swing sleeve as E1, the earnings book (see EarningsSignalConfig).
    Breakers are S5's: a 3-loss streak halves size (losing streaks only ever
    cut risk), a 5% daily loss stops the day, a 25% sleeve drawdown latches
    for a human. The research book had no loss-streak cut; the owner's rule
    adds it, so live returns after a losing run will trail the research."""
    from dataclasses import replace
    return replace(base or BotConfig(), swing_strategy='earnings', swing_sizing=swing_earnings_sizing(),
                   swing_exits=swing_earnings_exits(), swing_tight_exits=swing_earnings_tight_exits(),
                   swing_breakers=swing_pullback_breakers())


SWING_STRATEGIES = {'pullback': swing_pullback_config, 'leader': swing_leader_config,
                    'earnings': swing_earnings_config}
