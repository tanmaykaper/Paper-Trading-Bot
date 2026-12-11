# Swing revival — S5, sentiment and the risk governor (Dec 2026)

The brief: bring back an active swing sleeve (2–10 session holds), wire in
the sentiment engine that was sitting unused, and put deterministic capital
preservation around a ₹1,40,000 floor — without overfitting, without
dropping real costs, without sizing up after losses, and with nothing
trading for real until walk-forward evidence says so.

This document is the record: what was wrong, what was built, what the
evidence says, and what is left for the owner to decide.

**Where it stands (11 Dec 2026).**
- **S5 failed** its walk-forward gate (section 4).
- **The lab found why.** Swing buys bounces that fade, and a ~0.5% round
  trip outweighs every short-horizon drift except the momentum leaders'
  (section 6).
- **Its replacement, L1** (a leader pullback held up to 30 sessions),
  **passed a sealed holdout:** 192 trades, +3.08% net a trade, t 2.13
  (section 7).
- **But it made almost nothing since Jul 2024,** and it does not beat
  momentum's short-run returns. It only has shallower bad quarters.
- **L1 now runs in shadow on paper.** Capital is the owner's decision
  (section 5).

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
| KILLED | window spent below the floor, or equity ≤ ₹1,32,000 at any close | no new swing entries (momentum keeps trading under its own 55% latch: owner's decision, 11 Dec 2026, after section 4); every open position keeps its stops and exits; `state/governor/KILL_REPORT.md` written and an email alert sent. Latched: recovery does not lift it. Deleting `state/governor/GOVERNOR_KILLED` lifts it and re-bases the levels on that day's equity |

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
2016 (`gh workflow` input `study=swing_wf`). Results: section 4 below.

---

## 4 · Results (run 48715731614, 11 Dec 2026)

All 2,648 listed NSE symbols returned data; 1,784 were ever liquid. U1 has 256 names and U2 1,755. Data runs to 11 Dec 2026. Every fill pays Zerodha CNC charges and 5 bps slippage a side. **Sentiment is neutral throughout** (no dated archive), so A2 − A1 is the governor alone.

**The three books, 2 Jul 2018 → 11 Dec 2026 (₹1,50,000 each):**

| book | final | CAGR | max DD | Sharpe | Sortino | swing trades | swing win | swing PF | swing avg hold |
|---|---|---|---|---|---|---|---|---|---|
| A0 momentum only (today's book) | ₹14,84,392 | +32.0% | −52.9% | 1.15 | 1.63 | — | — | — | — |
| A1 momentum ₹1.0L + S5 ₹0.5L | ₹10,26,891 | +26.2% | −48.4% | 1.11 | 1.58 | 239 | 38% | 0.57 | 4.3 sessions |
| A2 A1 + sentiment (neutral) + governor | ₹1,33,954 | −1.4% | −23.2% | −0.33 | −0.44 | 9 | 11% | 0.61 | 3.8 |
| A2s governor halts swing only | ₹10,38,332 | +26.4% | −46.7% | 1.14 | 1.63 | 9 | 11% | 0.61 | 3.8 |

Momentum made 306–307 round trips, 51% winners, held for about 65 sessions each. A0 reproduces the earlier momentum research (rounds 6–11), which checks the harness.

**The S5 sleeve on its own (₹50,000):**

| run | trades | win | PF | mean net R (t) | net ₹ | charges ₹ | CAGR | max DD |
|---|---|---|---|---|---|---|---|---|
| U1, the live list | 239 | 38% | 0.57 | −0.18 (−2.5) | −11,816 | 5,688 | −3.2% | −25.2% |
| U2, every liquid NSE name | 100 | 27% | 0.24 | −0.31 (−5.6) | −12,292 | 2,432 | −3.4% | −25.9% |
| U1, 15 bps slippage | 130 | 35% | 0.37 | −0.21 (−3.6) | −11,304 | 3,096 | −3.1% | −25.0% |
| U1, stop 2.0 × ATR | 230 | 39% | 0.57 | −0.19 (−2.5) | −12,124 | 5,646 | −3.3% | −25.6% |
| U1, stop 3.0 × ATR | 285 | 39% | 0.62 | −0.16 (−2.6) | −11,818 | 6,689 | −3.2% | −25.2% |
| S4b as deployed (reference) | 225 | 53% | 0.73 | −0.05 (−1.5) | −12,774 | 7,774 | −3.5% | −27.0% |

- Every continuous run hit the sleeve's 25% drawdown latch and stopped opening trades; on U1 that happened before Aug 2023. The yearly folds below, each with fresh capital, show the latch is not what makes it lose.
- The loss is not charges: before charges (after slippage), U1 was −₹6,128.
- 182 of 239 trades were closed as dead (under +0.5R after 5 sessions), for −₹11,676. The 18 held the full 10 sessions made +₹7,578.
  - That pattern invites tuning the dead-trade rule. It was not tuned: the whole history has now been seen, so any change would be fitted to it, and a new rule needs a new pre-registered test on data that comes later.
- The conviction tier did not separate winners from losers: A+ −0.12R, A −0.26R, B −0.13R.
- Stop exits averaged −1.57R, because R is measured from the actual fill. An open that gaps down near the stop shrinks R, and fixed charges then weigh more. In rupees they lost ₹383 each, less than the ₹500 planned. Profit factor and rupee P&L are the robust measures, and they agree.

**Walk-forward folds (a fresh ₹1,50,000 book each July):**

| fold | A0 | A1 | A2 | A1 max DD | A2 max DD | swing trades | swing net ₹ | swing mean R | governor |
|---|---|---|---|---|---|---|---|---|---|
| 2018–19 | −7.3% | −6.0% | −10.7% | −23.9% | −23.2% | 21 ⚠ | −1,203 | −0.17 | killed 8 Oct 2018 |
| 2019–20 | +6.7% | +0.8% | +1.5% | −29.4% | −9.4% | 35 | −5,869 | −0.51 | killed 23 Aug 2019 |
| 2020–21 | +140.1% | +87.8% | +87.8% | −9.3% | −9.3% | 77 | −4,689 | −0.09 | normal |
| 2021–22 | +1.1% | +4.6% | +4.6% | −34.9% | −34.9% | 70 | +1,425 | −0.14 | normal |
| 2022–23 | +31.7% | +19.2% | +19.2% | −24.8% | −24.8% | 35 | −1,135 | −0.06 | normal |
| 2023–24 | +106.3% | +66.9% | +66.9% | −14.8% | −14.8% | 72 | −2,433 | −0.08 | normal |
| 2024–25 | +23.6% | +12.5% | +12.5% | −22.1% | −22.1% | 62 | −2,016 | −0.08 | 1 recovery, recovered |
| 2025–26 | −8.3% | −5.4% | −6.4% | −23.0% | −15.3% | 40 | −1,646 | −0.16 | killed 29 Dec 2025 |

⚠ fewer than 30 trades. Swing lost money in 7 of 8 years and had a negative mean R in all 8. In 5 of 8 years A1 trailed A0: the ₹50,000 earned less in swing than in momentum.

**Underperforming regimes:**
- Every regime for S5: the 2018–19 smallcap bear, the COVID crash, the 2020–21 boom, the 2022 chop and 2023–26.
- 2018–19, 2019–20 and 2025–26 for the governed book: the governor killed it in the first drawdown, and the book then forfeited the recovery.
- Statistically, the fold trade counts (21–77 a year) are too few to judge any single year. The pooled 239 and 100 are enough to reject a positive edge at the usual levels.

**Gate (pre-registered):**

| rule | result | measured |
|---|---|---|
| G1 trades | ❌ | 239 closed, but 0 after Aug 2023 (the latch) |
| G2 edge | ❌ | −0.18R, t −2.5; U2 −0.31R |
| G3 stability | ❌ | −₹11,816 in 2018–23, nothing in 2023–26; positive in 1 of 8 folds |
| G4 hurdle | ❌ | −3.2% CAGR against 6.5% |
| G5 drawdown | ❌ | −25.2% against −20% |
| G6 costs | ❌ | −0.21R at 15 bps |
| G7 book | ✅ | A1 −48.4% max DD vs A0 −52.9%; Sharpe 1.11 vs 1.15 |

**Verdict: FAIL.** S5 gets no capital. It runs only as a shadow sleeve, on notional money, so the sentiment layer builds the dated, point-in-time record that a future honest test of sentiment needs. Whether to keep even that running is the owner's call (section 5).

**What the governor costs.** As specified, a kill also halts momentum buys.
- Started in Jul 2018, the governed book hit the hard floor on 8 Oct 2018 and ended at ₹1,33,954. The same book without the governor ended at ₹10,26,891.
- Across the folds it killed in 3 of 8 years and beat the ungoverned book once (2019–20, where it sidestepped the COVID crash).
- Halting only new swing entries (A2s) protects the same thing at no cost to momentum: ₹10,38,332.
- A ₹1,32,000 hard floor sits 12% under the start. Momentum's ordinary drawdowns are 30–50%, so the momentum-halting kill switch fires in ordinary years, not just rare ones.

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
4. **Decided (11 Dec 2026): a kill halts swing only.** Halting momentum buys too would have fired in 3 of 8 years from a ₹1,50,000 start, and over 2018–26 ended the book at ₹1,33,954 against ₹10,26,891 (section 4). Momentum keeps its own 55% drawdown latch. `GovernorConfig.kill_halts = ('swing', 'momentum')` opts it back in.
5. **Owner decision: the shadow sleeve.** S5 failed its gate, so it gets no capital. Keeping it in shadow costs only Actions minutes and builds the sentiment log. Setting swing back to `retired` in `state/sleeves.json` stops it. *Superseded 11 Dec 2026: the shadow sleeve runs L1 (section 7).*
6. **Owner decisions on L1 (section 7).**
   - **Capital.** It passed its holdout. The forward-record rule in item 1 still applies: ≥ 40 closed shadow trades with a positive mean, about a year at L1's pace. Its flat 2024–26 is the reason not to shortcut that rule.
   - **Holding window.** Holds run 2–30 sessions, 21 on average, not the 2–10 originally asked for. Every 2–10 session design lost money after costs (section 6).
   - **Risk per trade.** 1.0%. 1.5% did worse under the 5% total-risk cap (section 7).
   - **What to expect.** L1 steadies the book; it does not out-earn momentum.

## 6 · Why swing loses here, and what the lab found (rounds 1–2, discovery only)

After S5 failed, the owner asked for the cause and a fix rather than a
verdict. The swing lab (`nsebot/research/swing_lab.py`, `swing_lab2.py`)
looked only at Jul 2017 – Jun 2022: the fetch stopped there and every array
was cut there again, so Jul 2022 onward stayed sealed for one confirmatory
run. Both rounds were committed before they ran. Every company listed by
30 Jun 2022 was fetched (1,712; 100% returned, 1,011 in the panel).

**Diagnosis (round 1, run 48792210532).** Ten sessions after each trigger,
excess return over the equal-weight market, clustered by date:

| trigger | 10-session excess | t |
|---|---|---|
| S5 pullback-reversal | −1.22% | −3.7 |
| S4b 3-day dip | +0.23% | 0.9 |
| breakout (20-day high, volume) | −0.02% | — |
| 52-week high | −0.12% | — |
| gap-up | −0.41% | — |
| short-term winners (top 5-day) | −0.29% | −4.9 |
| **momentum leaders (top 10% 12-1), any day** | **+0.58%** | **8.7** |
| leader breakout | +0.92% | 3.1 |
| leader pullback to EMA-20 | +0.42% | 2.6 |
| leader volatility-contraction breakout | +0.95% | 2.4 |

Three findings explain S5's loss:

1. **It buys on the wrong side.** Its "reversal bar" fires after the bounce
   has happened; ten sessions later those stocks trail the market by 1.2%.
2. **Costs beat short drifts.** A CNC round trip costs 0.48–0.54% at ₹7–10k
   (STT both legs, stamp, DP ₹15.34, GST). Outside the leaders, no trigger
   drifts that much in ten sessions.
3. **Its exits cut the few winners.** 372 of 520 S5 trades left through the
   dead-trade exit (−₹19,090); the 31 that reached the 10-session limit
   made +₹14,530.

**The fix the data supports (round 2, run 48795979332).** Trade with the
leaders' drift and hold long enough for it to beat the cost. Holding time
was the variable (10/15/20/30 sessions, trail vs plain hold, 24
configurations). Mean net return a trade:

| design | 10 | 15 | 20 | 30 sessions |
|---|---|---|---|---|
| leader pullback, plain hold | +0.82% | +1.23% | +1.49% | +3.19% |
| leader VCP breakout, plain hold | +0.96% | +1.47% | +3.24% | +4.37% |

Trail exits stayed flat as the hold lengthened. A trail cuts exactly the
drift the leaders carry.

The mechanical rule (R1 ≥ 100 trades, ≥ 30 per half; R2 t ≥ 2; R3 both halves
positive; R4 positive at 15 bps; R5 drawdown under 25%; then a plateau check
on the neighbours) **selected L1: leader pullback, 30-session hold, market
filter**:

- 200 trades, 46% won, profit factor 1.46.
- +3.19% net a trade (t 2.46), average hold 22 sessions.
- 2017–19 +₹6,704, 2020–22 +₹24,643; +2.97% a trade at 15 bps.
- Sleeve CAGR +10.5%, max drawdown −17.8%, Sharpe 0.91.
- Every neighbour stayed positive: top 5%/20% leaders, stop 2.0/3.0 ATR, hold 25/35.

Sixty configurations were tried across the two rounds, so a t of 2.5 here is
weak evidence. The holdout is the test.

**Against momentum (discovery, ₹1,50,000 each):**

| book | CAGR | max DD | 3-month median | 3-month worst decile |
|---|---|---|---|---|
| momentum B4 | +32.5% | −48.6% | +7.5% | −17.7% |
| L1 sleeve alone | +10.5% | −17.8% | +2.3% | −6.3% |
| momentum ₹1L + L1 ₹50k | +27.2% | −44.0% | +6.8% | −14.7% |

Discovery says L1 is the steadier sleeve, not the faster one. Its bad
quarters are much shallower, but its typical quarter earns about a third of
momentum's. Two of its terms are outside the owner's brief and are theirs
to accept or refuse: holds run 2–30 sessions (22 on average), not 2–10; and
it does not beat momentum's typical short-run return.

## 7 · The sealed holdout: L1 on Jul 2022 – Dec 2026 (run 48803616550, 11 Dec 2026)

L1 was built into the live engine first (`nsebot/signals/leader.py`,
`config.swing_leader_config()`). A test confirms the live signal fires on
exactly the lab rule's stocks and days, with the same stops and order. The
study and its gate were committed before any bar after 30 Jun 2022 was
looked at (`nsebot/research/swing_holdout.py`, commit 02dcc83), and it ran
once.

Coverage was 100% of today's 2,648 listed symbols (1,707 in the panel). The
replay used the live SwingEngine with its cap stack and breakers, momentum's
names excluded, neutral sentiment, Zerodha charges and 5 bps slippage.

**Verdict: PASS on all six rules — narrowly on two.**

| rule | result |
|---|---|
| H1 trades | 192 closed (84 before Jul 2024, 108 after) |
| H2 edge | +3.08% net a trade, **t 2.13** (needs 2.0) |
| H3 halves | **+₹33,280, then +₹412** |
| H4 costs | +2.91% a trade at 15 bps a side |
| H5 drawdown | sleeve max −21.3% (limit −25%), latch never fired |
| H6 replica | the lab's own simulator: +₹18,890 on 198 trades (+2.04% a trade, t 1.63) |

| run | trades | win | PF | net / trade | net ₹ | costs ₹ | CAGR | max DD | Sharpe | Sortino |
|---|---|---|---|---|---|---|---|---|---|---|
| **L1, 1.0% risk (the test)** | 192 | 45% | 1.44 | +3.08% | +33,692 | 5,963 | +13.5% | −21.3% | 1.08 | 1.57 |
| L1, 1.5% risk | 181 | 44% | 1.32 | +2.31% | +25,976 | 5,966 | +10.6% | −19.5% | 0.80 | 1.16 |
| L1, lab replica | 198 | 43% | 1.26 | +2.04% | +18,890 | 5,814 | +8.4% | −22.1% | 0.71 | 0.98 |

Where the money came from: 100 trades held the full 30 sessions (87% won,
+₹1,06,192) and 92 were stopped (−₹72,500). The edge is the hold. Average
hold was 21.5 sessions.

**Year by year (Jul–Jun):**

| year | L1 sleeve | momentum ₹1.5L | book (mom ₹1L + L1) | L1 trades | L1 net ₹ |
|---|---|---|---|---|---|
| 2022-23 | +18.3% | +31.7% | +26.1% | 35 | +5,234 |
| 2023-24 | +44.8% | +98.7% | +81.4% | 49 | +28,046 |
| 2024-25 | −1.3% | +39.0% | +29.5% | 43 | −2,898 |
| 2025-26 | +2.1% | +7.1% | +9.4% | 40 | +1,667 |
| 2026-27 to date | +0.6% | +33.0% | +33.5% | 25 ⚠ too few | +1,643 |

**Flags — read these before giving it money:**

- **It has made almost nothing since Jul 2024.** 108 trades netted ₹412.
  Nearly all of the profit came from the 2023–24 small- and mid-cap rally.
  The gate passed, but the recent regime is flat. The forward record has to
  show the edge is still there.
- **The evidence is thin.** t = 2.13 on the live engine and 1.63 on the
  lab's replica, after 60 configurations were searched in discovery. Each
  year holds only 35–49 trades.
- **Survivorship.** Companies delisted since 2022 are missing from today's
  list, which flatters every long strategy here, momentum included.
- **1.5% risk is worse here, not better.** The 5% cap on total open risk
  fits only about three full positions at 1.5%. The book becomes more
  concentrated rather than larger. Raising that cap to 7.5% would put more
  total money at risk, and it was not tested.
- **It never tripped the governor.** In this window, momentum + L1 never
  fell below ₹1,40,000.

**The short-run question, defined before the run.** L1 beats momentum in the
short run only if its median rolling 63-session return AND its 10th
percentile are both higher than momentum's on ₹1,50,000.

| curve | CAGR | max DD | Sharpe | 21d median | 21d p10 | 63d median | 63d p10 | 63d % up | 126d median |
|---|---|---|---|---|---|---|---|---|---|
| L1 sleeve | +13.5% | −21.3% | 1.08 | +0.9% | −4.4% | +1.3% | −6.7% | 57% | +3.5% |
| momentum ₹1.5L | +46.0% | −33.2% | 1.51 | +4.1% | −9.0% | +11.1% | −13.7% | 69% | +17.2% |
| book: mom ₹1L + L1 ₹50k | +40.0% | −28.8% | 1.60 | +3.5% | −7.6% | +9.5% | −11.5% | 70% | +14.9% |

**Answer: no.** L1's typical quarter earned +1.3% against momentum's +11.1%.
Only its bad quarters are better: the worst tenth lost 6.7% against 13.7%.
Adding it to the book gave a shallower drawdown (−28.8% vs −33.2%) and a
slightly higher Sharpe (1.60 vs 1.51), and cost 6 points of CAGR
(40.0% vs 46.0%).

No swing design tested (S4b, S5, and the lab's 60 configurations)
produced short-run returns above momentum's under the owner's cost and
risk rules. The reason is structural:
- Momentum holds ten names fully invested.
- A 1%-risk swing sleeve with five slots is rarely fully invested.
- Each trade pays ~0.5% in round-trip charges.

**What changed, 11 Dec 2026.**
- The shadow sleeve now runs L1 instead of S5 (`state/sleeves.json`,
  `"strategy": "leader"`). It is paper only, on ₹50,000 notional capital.
- It ranks every liquid NSE stock, so its run fetches the whole NSE list
  each session. Until now only the momentum rebalance did that.
- Sentiment keeps its confluence/veto role and keeps building the dated log.
- Nothing is in the book, and no money moves.
