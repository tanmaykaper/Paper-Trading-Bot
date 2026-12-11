# Swing revival — S5, sentiment and the risk governor (Dec 2026)

The brief: bring back an active swing sleeve (2–10 session holds), wire in
the sentiment engine that was sitting unused, and put deterministic capital
preservation around a ₹1,40,000 floor — without overfitting, without
dropping real costs, without sizing up after losses, and with nothing
trading for real until walk-forward evidence says so.

This document is the record: what was wrong, what was built, what the
evidence says, and what is left for the owner to decide.

---

## 1 · Diagnosis (read-only audit, before any code changed)

**Why swing was off.** Not a bug, a broken feed or filter paralysis. S4b
(dip reversion) was retired on 3 Nov 2026 on evidence (docs/DIAGNOSIS.md):
it passed out-of-sample on 2023–26 (+0.69% a trade, t ≈ 1.8) but lost money
on the untouched 2018–23 window (−3.4% CAGR), the full engine made +2.9% a
year — less than a liquid fund — and it used about 11% of its capital. Its
live record was 4 trades, +₹1,682: too few to mean anything either way.

**Why sentiment was disconnected.** It never was connected. The engine
(Loughran-McDonald lexicon, negation handling, a recency-weighted
aggregator and a veto) lived only in `legacy/sentiment_engine.py`, used by
the retired V1 runner. The V3 rebuild never ported it, for a stated reason
(`legacy/run_paper_trading.py`): there is no free, dated archive of Indian
market headlines, so it cannot be backtested without look-ahead. It also had
no cache, no log and no defence against Yahoo/Google throttling.

**The ₹1.5L → ₹1.4L drawdown.** The book was ₹1,47,015 on 10 Dec 2026, not
₹1,40,000; the trough was ₹1,34,940 on 25 Nov. Of the net −₹2,985 since
inception:

| sleeve | net | note |
|---|---|---|
| intraday | −₹5,921 | 75 trades; gross −₹2,679, charges ₹3,242. No edge, and costs doubled the loss |
| swing (S4b) | +₹1,682 | 4 trades |
| momentum | +₹1,254 | marked to market; it fell 9% into 25 Nov and recovered |

So: charges plus an intraday sleeve with no edge, then ordinary momentum
volatility. Not wide stops, and not idle capital (momentum is fully invested).

---

## 2 · What was built

Separation of concerns is enforced by the code's structure, not by
convention:

```
 bars ──► signals/pullback.py ──► Signal (technical setup, 3 quality points)
 news ──► sentiment/ ───────────► SentimentReading (score, confidence, veto) — nothing else
                                   │
                  risk/conviction.py: tier = technical ± one notch; veto = skip
                                   │                       (pure function, no I/O)
 book equity ─► risk/governor.py ──► GovernorDirective (entries? risk x? min tier? tighter trails?)
                                   │
              risk/sizing.py ──────► shares = 1% of equity x multipliers (each in [0, 1]) / stop distance
              risk/exits.py  ──────► ATR stop, breakeven, chandelier trail, dead-trade and time exits
```

The sentiment layer never sees equity, positions, stops or sizes, and no
decision code ever sees its text. A tier changes only *whether and in which
order* a setup is taken — never its size.

| module | role |
|---|---|
| `nsebot/signals/pullback.py` | **S5 pullback-reversal.** Liquid (₹50+, ₹5 cr median value), close > EMA-200, a ≥8% fall in 3 sessions within the last 5, then a reversal bar: close above the prior high on ≥1.2x volume. Stop 2.5 x ATR(14), kept within 2.5–10%. Quality points: EMA-50 > EMA-200, volume ≥1.5x, close in the top quarter of the bar. |
| `nsebot/risk/conviction.py` | Tiers C < B < A < A+. 3 points A+, 2 A, else B. Sentiment ≥ +0.10 (confidence ≥ 0.35) one notch up; ≤ −0.10 one down; a veto blocks the entry; a missing opinion changes nothing. |
| `nsebot/sentiment/` | Lexicon scorer ported exactly from legacy; point-in-time aggregation (a headline stamped after the reading's time is dropped); typed source failures; a provider that never raises (timeout, HTTP 429, budget, bug → neutral reading with the reason); per-source pacing and a circuit breaker; same-session cache; append-only point-in-time log (`sentiment_log.csv`). |
| `nsebot/risk/sizing.py` | `fixed_risk` mode: 1.0% of sleeve equity per trade (config hard-capped at 1.5%); regime, breaker and governor multipliers must each lie in [0, 1] or sizing raises — no code path can size up after losses. A trade whose round-trip charges and slippage exceed 0.15R is skipped. |
| `nsebot/config.py` | S5 exits: breakeven at +1R, chandelier 3 x ATR, 2 x ATR once +2R, dead trade (< +0.5R after 5 sessions) closed, 10-session maximum. Loss streak: 3 losses halve size until a win or 5 sessions. |
| `nsebot/risk/governor.py` | **RiskGovernor** (below). |
| `nsebot/book_governor.py` | One writer: the momentum run marks the whole real book and advances the governor; swing reads the stored directive. Ticker locks: swing never opens a name momentum holds or is buying. |

### The RiskGovernor

`INITIAL_CAPITAL = 150000`, `FLOOR_CAPITAL = 140000`, hard floor `132000`
(−12%). One input per session: the book's closing equity.

| regime | when | effect |
|---|---|---|
| NORMAL | equity ≥ ₹1,40,000 | risk x1.0 (1% a trade), tier B and up |
| RECOVERY | equity < ₹1,40,000 | a window of 3 cycles x 5 sessions (the momentum rebalance period), counting the breach session; swing risk x0.5, A+ setups only, tighter trails on every open swing position. Closing back at or above the floor resets to NORMAL; a re-breach within 5 sessions of a reset resumes the old window instead of buying a new one |
| KILLED | window spent below the floor, or equity ≤ ₹1,32,000 at any close | no new entries in swing *and* momentum buys; every open position keeps its stops and exits; `state/governor/KILL_REPORT.md` written and an email alert sent. Latched: recovery does not lift it. Deleting `state/governor/GOVERNOR_KILLED` lifts it and re-bases the levels on that day's equity |

Re-running a session replaces its mark without double-counting; sessions out
of order are an error; NaN equity is refused; a kill is final for its
session. All of it is in `tests/test_governor.py`.

### Capital and conflicts

- Target split once swing is promoted: momentum 2/3, swing 1/3
  (`_allocation` in `state/sleeves.json`). Until then nothing moves.
- Momentum has priority on tickers; swing declines a name momentum holds or
  is buying. If momentum later buys a name swing holds, both hold it until
  swing's exit (at most 10 sessions).
- Swing risk is 1% of the *swing sleeve's* equity, so a full sleeve of 5
  positions risks 5% of ₹50,000 — ₹2,500, 1.7% of the book.

### Execution safety: the shadow sleeve

Swing is `shadow` in `state/sleeves.json`: its engine runs end to end every
evening on ₹50,000 of notional capital in `state/shadow/swing/`, outside the
book total, with live sentiment logged. The CLI refuses a live broker for a
shadow sleeve and refuses to start while the old real swing ledger still
holds anything. Nothing about the real book changes.

---

## 3 · Walk-forward evidence

Pre-registered in `nsebot/research/swing_wf.py` (committed before the first
run); run on GitHub Actions on every NSE-listed stock's daily bars since
2016. Results: section 4 below.

---

## 4 · Results

_Filled in from the Actions run._

---

## 5 · Promotion procedure and the owner's decisions

1. Swing moves from shadow to paper capital only if the walk-forward gate
   passes **and** the shadow record reaches ≥ 40 closed trades with positive
   mean net R, **and** the owner edits `state/sleeves.json` (`"status":
   "active"`, and momentum's capital is split by hand). No code does it.
2. Live (Kite) execution of swing additionally requires flipping
   `NSEBOT_BROKER`; the momentum sleeve has no live order path at all.
3. Sentiment's value can only be measured from the forward point-in-time log
   (`state/shadow/swing/sentiment_log.csv`). A later pre-registered study
   should compare shadow trades by sentiment bucket once ≥ 200 readings on
   traded signals exist.
4. **Owner decision — what a kill halts.** As specified, a kill halts
   momentum buys as well as swing entries. Momentum's own history
   (worst backtest drawdown about −53%) makes a ₹1,32,000 hard floor likely
   to trip in an ordinary momentum drawdown and then sit in cash until a
   human resets it. Section 4 measures that cost (A2 against A2s). To make
   the kill swing-only, set `GovernorConfig.kill_halts = ('swing',)`.
