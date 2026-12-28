# Swing revival — S5, sentiment and the risk governor (Dec 2026)

The brief: bring back an active swing sleeve (2–10 session holds), wire in
the sentiment engine that was sitting unused, and put deterministic capital
preservation around a ₹1,40,000 floor — without overfitting, without
dropping real costs, without sizing up after losses, and with nothing
trading for real until walk-forward evidence says so.

This document is the record: what was wrong, what was built, what the
evidence says, and what is left for the owner to decide.

**Where it stands (12 Dec 2026).**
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
- **Rounds 3–4 tested the published trader setups and a concentrated
  leader rotation** (41 more configurations, section 8). The one design
  selected, Minervini's VCP held 30 sessions, failed its 2022–26
  confirmation, and no rotation passed. All four rounds point the same
  way: the edge is in the strongest stocks, held for weeks, and the
  momentum engine already trades that.
- **Post-results drift is real** (section 9). Held as a broad book with
  wide stops (section 10), it made about +11% a year on 2022–26, against
  +2.3% for the tight-stop version. But it failed its clean check on
  2014–17 and still made well under half of momentum's return.
- **E1, that book, runs on main from 12 Dec 2026** on its own ₹50,000 of
  paper money, logged separately from the book, with a daily NSE results
  feed (section 12). Momentum is unchanged.
- **Standing aside around Budgets and election results did not help**
  (section 13), so E1 has no such rule.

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
looked at (`nsebot/research/swing_holdout.py`, commit 2d66099), and it ran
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

## 8 · The traders' methods, and concentrated leader rotation (rounds 3–4, 11 Dec 2026)

The owner rejected "swing doesn't beat momentum" as an answer and asked for
what working swing traders actually do, built and tested properly. Two
more labs, each committed before it ran, on the same data (all 2,648 NSE
symbols, 100% returned; discovery Jul 2017 – Jun 2022, confirmation of the
selected design only on Jul 2022 – Dec 2026), Zerodha charges on every
sale, 5 bps slippage a side.

**Round 3 (`swing_lab3.py`, run 48813859936): the published setups, built
exactly.**
- The setups: Kullamägi breakouts and episodic pivots, Minervini's trend
  template + VCP, Raschke's Holy Grail, Connors' RSI-2 and Bonde's
  momentum bursts.
- The management: sell half into strength on day 3, move the stop to
  breakeven, and trail the rest on EMA-10/20.
- Compared against a plain 30-session hold.
- 32 configurations.

What each setup does next (excess over the equal-weight market, discovery):

| setup | events | 10 sessions | 40 sessions | t (20 sessions) |
|---|---|---|---|---|
| VCP (trend template + contraction breakout) | 1,766 | +0.83% | +2.93% | 3.9 |
| leader pullback (L1's entry) | 4,674 | +0.42% | +1.22% | 3.1 |
| RSI-2 under 5, above the 200-day | 14,102 | +0.45% | +0.73% | 4.1 |
| Kullamägi breakout | 178 | +0.48% | +0.40% | 0.5 |
| Holy Grail | 1,930 | −0.59% | −0.08% | −1.5 |
| momentum burst (+4% day) | 12,675 | −0.34% | −0.25% | −2.0 |
| episodic pivot (gap ≥ 8%, ≥ 3× volume) | 63 | −4.09% | −4.20% | −1.5 |

- **Gap-ups and bursts reverse on NSE.** Episodic-pivot trades lost 4.6–6.5%
  each.
- **RSI-2 has a real bounce, but it is smaller than the cost of a round
  trip.** It won 58% of trades and still lost 0.14–0.19% a trade.
- **The traders' profit-taking hurts here.** Selling half on day 3 and
  trailing on EMA-10/20 cut VCP's average winner from 2.3R to 0.9–1.2R.
  Its mean fell from +4.2% to +1.1–1.4% a trade.
- **Selected: VCP, plain 30-session hold, market filter.**
  - 189 trades, +4.24% a trade (t 2.86), sleeve CAGR +18.3%, max DD −20.7%.
  - Every neighbour stayed positive.
- **Confirmation: FAIL** (R2 t 1.32, R3 second half −₹1,367).
  - 163 trades, +1.60% a trade, CAGR +7.4%, max DD −21.4%.
  - Years: 2022–23 +17.4%, 2023–24 +17.0%, 2024–25 −3.5%, 2025–26 +6.1%.
  - Like L1, it earned in 2022–24 and stalled after.

**Round 4 (`swing_lab4.py`, run 48818780499): concentrated leader rotation
with stops.**
- Five of the top-ranked names, rotated weekly, each sold when it leaves
  the top 15.
- Ranked by 3-month return, 6-month return, or the traders' 1/3/6-month
  composite.
- Each position has an ATR stop and is sized to 1.5% risk, at most 20% of
  the sleeve.
- 9 configurations.

| design | trades | net / trade | t | CAGR | max DD | 3m median | 3m p10 |
|---|---|---|---|---|---|---|---|
| 6-month rank, 2.5 ATR stop | 163 | +9.31% | 1.71 | +36.5% | −40.8% | +4.0% | −12.4% |
| 3-month rank, 2.5 ATR stop | 230 | +3.46% | 1.23 | +16.3% | −41.6% | −0.7% | −14.9% |
| composite rank, 2.5 ATR stop | 314 | +1.62% | 0.92 | +9.6% | −49.6% | −3.4% | −13.3% |
| any rank, chandelier trail | 248–348 | −0.16% to +2.24% | — | −3.7% to +13.5% | −32% to −48% | — | — |
| round 1's 3-month rotation, no stops | 182 | +6.52% | 1.80 | +38.5% | −45.9% | +5.9% | −16.1% |
| momentum ₹1.5L (B4) | — | — | — | +32.5% | −48.6% | +7.5% | −17.7% |

- **Nothing passed.** Every design fell 32–50% (R5 allows 25%), and none
  reached t 2.
- Stops barely change a leader's drawdown. A 2.5 or 3.5 ATR stop on these
  names mostly sits at the 10% cap, and the losses come from many stops in
  a row in a falling market.
- Trailing them cuts the winners.
- **No configuration reached momentum's typical quarter.** The 6-month
  rank earned more a year than momentum (+36.5% vs +32.5%), but its median
  quarter was weaker (+4.0% vs +7.5%).
- No confirmation was run.

**What four rounds (101 configurations) say works, and what does not.**

| question | answer from the data |
|---|---|
| which stocks | the strongest by 6–12-month relative strength; setups outside them lose |
| when | only while the equal-weight market is above its 50-session average |
| how long | weeks, not days: the edge grows from +0.8% a trade at 10 sessions to +3–4% at 30 |
| profit-taking | none early: partial sales and tight trails cut the winners that pay for the losers |
| what loses | gap chasing, burst chasing, oversold bounces, short-term winners, fast rotation |
| costs | ~0.5% a round trip, so a design must earn well over that per trade |

That is the momentum engine's design. It owns the top ten by 12-1
strength, holds them for weeks, and pays costs only on rank changes. A swing
sleeve built on the same principles (L1, VCP) makes money, but less,
because sizing each trade to 1% risk keeps part of it in cash.

**Changes:** none to the live engine. L1 stays the shadow sleeve; the two
labs are research only.

## 9 · Earnings: post-results drift, dated by NSE (11 Dec 2026)

The owner asked for the earnings test next. NSE's own APIs (results
filings with the second they were disseminated, and results board
meetings) dated 21,609 results in discovery and 26,223 on Jul 2022 – Dec
2026, covering 98–100% of eligible names every year.
- The reaction (EAR) is the stock's excess return over the equal-weight
  market across day 0 and day 1.
- Day 0 is the dissemination session, or the next one after 15:30.
- The buy comes at the day-2 open, never earlier.

**Discovery (`earnings_lab.py`, run 48844233968; the first attempt, run
48843326490, stopped when NSE refused the stock list).**
- Strong reactions drift on.
  - Leaders (top 30% by 12-1) with EAR ≥ +8% beat the market by 6.85% over
    the next 40 sessions (145 events, t 3.81).
  - All names with EAR ≥ +8%: +1.24% (t 1.25).
  - Reactions under −8% kept falling: −2.78% (t −2.48).
- 12 trading designs; none passed.
  - The best, leaders with EAR ≥ 8% held 40 sessions, made +7.67% a trade
    (t 2.15), with both halves positive. But it had only 69 trades, and R1
    needs 100.

**Confirmation of the effect (`earnings_confirm.py`, run 48849973331).** One
hypothesis, fixed before the run: leaders' EAR ≥ +8% results beat the
market over 40 sessions, with t ≥ 2, both halves positive and ≥ 60 events.

| window | events | 20 sessions | 40 sessions | t (40) |
|---|---|---|---|---|
| Jul 2022 – Dec 2026 | 357 | +1.35% | **+2.76%** | **2.57** |
| before Jul 2024 | 124 | +0.07% | +1.24% | 0.69 |
| from Jul 2024 | 233 | +2.10% | +3.73% | 2.79 |

- **PASS.** The drift is real on NSE, but it is smaller than discovery
  suggested (+2.8% vs +6.9%).
- Unlike L1 and VCP, it was strongest after mid-2024.
- The window also showed drift in both directions for all names:
  - EAR ≥ +4%: about +1.2–1.4% over 40 sessions (t 2.1–2.9).
  - EAR under −8%: −1.7% (t −2.8).

**Traded on its own, it still earns little.**
- The trading version made +0.99% a trade over 89 trades (t 0.52), a
  +2.3% CAGR.
- The days right after results are noisy (the first 5–10 sessions are
  slightly negative), so L1's stop is hit on 54% of trades, at −11.3% on
  average.
- The 46% that reach the 40-session exit make +15.4% each.

The effect is confirmed, but a standalone 1%-risk sleeve can't harvest it.
It is better used as information inside the strategies that hold leaders
anyway: preferring names with strong results reactions, and leaving names
whose results were hit hard. That is a new design and needs its own test.
Nothing in the live engine changed.

## 10 · The earnings book: the same drift held broadly (12 Dec 2026)

The owner asked for a way to get more out of the 69-trade design. Its
problem was noise, not the signal: five large positions with L1's stop
(at most 10% away) were closed by results-week swings before the drift
arrived. `earnings_book.py` (committed before it ran; run 48942219951)
holds the same entry as a broad book instead:
- 10 slots with a stop 15% under day 1's close, or 15 slots with a 20% stop.
- Each position loses at most 1.5% of the sleeve at its stop, the owner's cap.
- Same charges, slippage, cost gate, momentum exclusion and day-2 entry.

Selection used Jul 2017 – Jun 2022 only (16 designs, rules R1–R5, then the
neighbour plateau). The clean check used Jul 2012 – Jun 2017, a window no
study had touched. Two earlier attempts (runs 48930271152, 48941435233)
measured nothing because NSE refused the runner; results from Apr 2017 on
were then dated from the earnings lab's saved NSE calendar, and NSE
answered for Oct 2011 – Mar 2017 (79,176 records, none refused).

**Selection.** Every broad version beat the 69-trade design on discovery.
The EAR ≥ 8% books made +7.6% to +14.7% a trade but fell short of 100
trades, so the selected design is the looser one:
**leaders top 30%, EAR ≥ 4%, 10 slots, stop 15%, hold 40, no market filter.**
All ten of its neighbours were positive.

| window | design | trades | net / trade | t | CAGR | max DD | 6m median | 6m median on ₹1.47L |
|---|---|---|---|---|---|---|---|---|
| Jul 2017 – Jun 2022 (selection) | broad book | 203 | +3.90% | 2.48 | +13.1% | −24.9% | +5.4% | +₹7,902 |
| | 69-trade design | 69 | +7.67% | 2.15 | +9.6% | −16.5% | +0.2% | +₹300 |
| | momentum ₹1.5L | — | — | — | +32.5% | −48.6% | +12.6% | +₹18,569 |
| Jun 2014 – Jun 2017 (clean check) | broad book | 55 | −0.67% | −0.38 | −1.2% | −13.6% | −0.1% | −₹145 |
| | 69-trade design | 15 | +0.87% | 0.23 | +0.7% | −4.7% | 0.0% | ₹0 |
| | momentum ₹1.5L | — | — | — | +4.2% | −42.7% | −2.3% | −₹3,408 |
| Jul 2022 – Dec 2026 (seen before) | broad book | 195 | +2.83% | 2.16 | +11.2% | −17.4% | +7.0% | +₹10,310 |
| | 69-trade design | 89 | +0.99% | 0.52 | +2.3% | −11.6% | +2.4% | +₹3,457 |
| | momentum ₹1.5L | — | — | — | +46.3% | −33.2% | +17.2% | +₹25,302 |

The 6-month figures for the broad book and the 69-trade design are on the
₹50k sleeve's curve, scaled to ₹1.47L.

**Verdict: not confirmed.**
- On the clean window it lost a little: −0.67% a trade on 55 trades.
- That window was weak evidence either way:
  - It began in Jun 2014, not Jul 2012: before then fewer than 200 of
    today's listed names had a 12-month score.
  - 55 trades is below the 100 the rules need. The discovery estimate
    (+3.9%) sits about 1.5 standard errors above the clean result.
  - It was a poor stretch for every leader-buying strategy: momentum made
    +4.2% a year with a −42.7% drawdown.
- On 2022–26 the broad book made about five times the 69-trade design's
  return (+11.2% against +2.3% a year), with both halves positive. That
  window had already been used, so it is not a test.

**Why it works better, where it works:** the stop now sits outside
results-week noise. Stops closed 26% of trades in 2022–26 against 54%
before, and time exits made +9.7% each.

**What it is not:** a match for momentum. Its typical six months on 2022–26
was +7.0% against momentum's +17.2%, with a shallower drawdown. Years were
uneven: +26.5% in 2024–25, −5.7% in 2025–26 and −2.2% so far in 2026–27.

Nothing in the live engine changed. Running the broad book in the shadow
sleeve would need a daily NSE results feed in the live bot, which NSE does
not always answer.

## 11 · Six-month outlook for the whole book (run 48946412954, 12 Dec 2026)

The owner asked what the book would return over the next six months with
momentum and swing running together. `book_outlook.py` replays three whole
books over Jun 2014 – Dec 2026 and measures every six-month (126-session)
stretch. The designs were fixed before the run; nothing was chosen.
- **A:** momentum on the whole book, as it runs today.
- **B:** momentum on ⅔, plus the old swing (S4b dip reversion) on ⅓, run
  through the live engine exactly as it ran until 3 Nov 2026.
- **C:** momentum on ⅔, plus the earnings book (§10) on ⅓.

All three use Zerodha charges and 5 bps slippage. Rupees are on the book
at the close of 11 Dec 2026, ₹1,44,040.

| book | worst 10% | 25% | median | 75% | best 10% | stretches that lost |
|---|---|---|---|---|---|---|
| A momentum alone | −₹22,861 (−15.9%) | −₹8,701 | **+₹12,370 (+8.6%)** | +₹44,495 | +₹97,195 | 37% |
| B momentum + old swing | −₹19,435 (−13.5%) | −₹7,031 | **+₹7,668 (+5.3%)** | +₹35,284 | +₹75,493 | 39% |
| C momentum + earnings book | −₹19,480 (−13.5%) | −₹5,771 | **+₹8,466 (+5.9%)** | +₹37,708 | +₹78,703 | 37% |

| window | A 6m median | B 6m median | C 6m median |
|---|---|---|---|
| Jun 2014 – Jun 2017 | −2.3% | −3.5% | −1.6% |
| Jul 2017 – Jun 2022 | +12.6% | +10.2% | +10.9% |
| Jul 2022 – Dec 2026 | +17.2% | +15.0% | +15.1% |
| since Jul 2024 | +2.8% | +2.5% | +3.7% |

- **Swing is not added on top of momentum; its third comes out of it.**
  - Pooled over 2014–2026, both swing books had a lower typical six months
    than momentum alone (+5.3% and +5.9% against +8.6%), and shallower bad
    stretches.
  - B was lower than A in every window.
  - C was lower than A in the two strong windows (2017–22, 2022–26) and
    slightly higher in the two weak ones (2014–17, since Jul 2024).
- **The old swing (S4b) lost money in 2014–17 (−₹5,506) and 2017–22
  (−₹12,173).** It hit its 25% drawdown latch in both. In 2022–26 it made
  +₹23,238. Its live +3.4% in Oct 2026 was 4 trades.
- **C did better than B in every window.** But the earnings book was chosen
  on 2017–22 and 2022–26 had already been seen, so C is optimistic there.
- **Six months is short.** Momentum alone lost money in 37% of six-month
  stretches, and the typical result since Jul 2024 was only +2.8%.
- **Caveats:** overlapping stretches share most of their days (12 years
  hold about 24 separate half-years). Delisted companies are missing,
  which flatters every long book.

---

## 12 · E1 in the shadow sleeve, with a daily NSE results feed (12 Dec 2026)

The owner asked for the earnings book (§10) to run in the bot. It runs as
**E1** in the shadow sleeve: ₹50,000 of notional money in
`state/shadow/swing/`, outside the book, paper only. It replaces L1 there.

**The feed** (`nsebot/results_feed.py`). Every swing run reads the last 45
days of NSE results filings, with plain requests and the earnings lab's own
parser, and merges them into a saved calendar
(`state/shadow/swing/results_calendar.csv`, kept for 400 days).
- It never raises: every failure becomes a status line in the run's report.
- If NSE refuses, the session is left untouched for a later scheduled run
  (they run hourly from 17:13 to 08:13 IST).
- The last run before the open (05:30–09:15 IST), or a manual run,
  processes the session anyway, with no results calendar. That means no
  new entries that day, while open positions still meet their stops and
  time exits.

**The signal** (`nsebot/signals/earnings.py`) dates each result with the
research code itself (`earnings_lab.event_sessions`): the dissemination
session, moved to the next one for a filing at or after 15:30 IST. The
reaction is the stock's return over day 0 and day 1 less the equal-weight
market's. A top-30% 12-1 momentum stock with a reaction of +4% or more
signals at day 1's close and fills at day 2's open. A test rebuilds the
research signal and stop on a synthetic market and requires the live ones
to equal them on every bar, in the same order.

**Sizing and exits, as tested:** 10 slots, 1.5% of sleeve equity at risk,
a tenth of the sleeve at most, 15% total open risk, a stop 15% under day
1's close, out after 40 sessions, no trail and no target. Names the
momentum sleeve holds or is buying are skipped, as in the research.

**Where live differs from the research** (each only lowers risk or is
neutral; none was in the tested numbers):
- The time exit fills at the 40th session's close; the research sold at
  the next open. A time exit needs no price, so this is not look-ahead.
- Three losses in a row halve the size until a winner or 5 sessions.
- The swing sleeve's 25% drawdown latch halts new swing entries until a
  person resets it. The research's worst fall was −24.9% (2017–22), so a
  repeat would come close to tripping it.
- The book's risk governor can halve risk and admit only A+ setups
  (results reaction ≥ 8%, a top-10% leader, its EMA-50 above its
  EMA-200). Its kill halts swing only.
- News sentiment can lift or lower a setup's grade or veto it. Adverse
  news lowers a setup below the normal minimum, so it is not bought. This
  layer has no history to test on; the forward log is its only record.

**What it can and cannot show.** E1 enters on about 40–45 results a year
(about 195 in 4½ years on 2022–26). A forward record of 40 closed trades
therefore takes about a year. It goes live only when the branch is merged
to main, because the scheduled runs use main.

---

## 13 · The Budget and election rule (run 48969019692, 12 Dec 2026)

The owner asked whether the swing should stand aside around events that
move the whole market. `event_guard.py`, committed before it ran, replays
the earnings book (§10) with and without a guard. **EV2** blocks fills on an
event session and the one before it; **EV5** blocks four sessions before
and the event session. The events are the 17 Budgets and 3 general-election
result days since 2014. RBI policy days were left out: no complete list of
meeting dates could be verified.

The rule fixed in advance: adopt EV2 only if its net over the three windows
is at least the unguarded book's and no window's drawdown is deeper.

| window | rule | trades | net / trade | net ₹ | CAGR | max DD |
|---|---|---|---|---|---|---|
| Jun 2014 – Jun 2017 | none | 55 | −0.67% | −1,278 | −1.2% | −13.6% |
| | EV2 | 55 | −0.67% | −1,278 | −1.2% | −13.6% |
| | EV5 | 54 | −0.38% | −328 | −0.6% | −11.8% |
| Jul 2017 – Jun 2022 | none | 203 | +3.90% | +40,570 | +13.1% | −24.9% |
| | EV2 | 200 | +3.62% | +34,620 | +11.5% | −30.7% |
| | EV5 | 195 | +3.94% | +38,651 | +12.6% | −32.8% |
| Jul 2022 – Dec 2026 | none | 195 | +2.83% | +27,684 | +11.0% | −17.4% |
| | EV2 | 197 | +3.05% | +30,100 | +11.8% | −18.0% |
| | EV5 | 190 | +3.64% | +36,876 | +13.9% | −20.3% |

**Verdict: not adopted.**
- EV2 made ₹63,441 over the three windows against ₹66,976 without it, and
  its drawdown was deeper in 2017–22 and 2022–26.
- The trades the guard stops did lose money (−5.0% and −2.6% a trade under
  EV2). But there were only 10 in each window, and the money they freed
  went into later trades that did no better.
- EV5 made more in total (₹75,199) but deepened the worst fall in both
  later windows (−32.8% and −20.3%). It was a reported variant, not the
  rule fixed in advance; adopting it now would be choosing after seeing the
  results.

**How the market moves on these days:** the typical move on an event day
was 0.93% either way, against 0.66% on an ordinary session. On average
the market fell 0.41% on the day and rose 2.50% over the next five
sessions, led by the 2024 election (−7.1%, then +11.6%). With 17 events
that average is mostly noise, but it gives no reason to stand aside.
Three Budgets fell on a weekend special session that the price data lacks
(2015, 2020, 2026), so those rows show the next trading day.

---

## 14 · When a result becomes public (28 Dec 2026)

**The problem.** NSE moved results to a new list, Integrated Filing, during
2025. E1's feed still asked the old one. By December it held 1 filing
against 2,522 board meetings and reported success, so results were dated by
the day of the meeting.

**What dates a result best.** The obvious repair was to read the new list.
A check of four NSE records against prices (runs 52332452457 and
52333774294) showed that this alone would not do. It covers the 6,160
results of Jul–Aug 2024, Jul–Aug 2026 and Oct–Nov 2026 for which a meeting,
a filing and an announcement all exist:

| record | day 0 against the announcement's | typical move on the session before · day 0 · after |
|---|---|---|
| board meeting | a session early for 56–62% | 1.8% · 2.5% · 3.4% |
| filing (old and new list) | a session late for 21–32% | 2.2% · 3.6% · 2.2% |
| the company's announcement | — | 1.6% · 3.8% · 2.4% |

- The move is the average size of a liquid stock's excess return that day.
  About 1.7% is an ordinary day. The reaction starts on day 0 only with the
  announcement: part of it comes before a filing's day 0, and most of it
  after a meeting's.
- Companies announce first and file the paperwork a median of 1–2½ hours
  later, often after 15:30. Where the filing falls in the next session, E1
  would measure its reaction from the close *after* the news.

**The change.** `fetch_calendar` reads announcements, both filing lists and
board meetings. The earliest timestamp in a results season counts, and a
meeting's date only where there is none. Revised filings are not new
results. The feed's report states the share of results that carry a time,
and warns when fewer than 80% of at least 50 do.

**Does E1 still hold?** The dates were chosen on accuracy before this was
run, and nothing was selected on returns. The same design, on the same
prices, dated three ways:

| window | dates | trades | net / trade | t | CAGR | max DD |
|---|---|---|---|---|---|---|
| Jul 2017 – Jun 2022 | as tested in §10 | 203 | +3.96% | 2.52 | +13.2% | −24.6% |
| | **announcements (now live)** | 221 | +4.33% | 2.98 | +16.2% | −24.6% |
| Jul 2022 – Dec 2026 | as tested in §10 | 200 | +2.72% | 2.12 | +10.1% | −17.5% |
| | new filing list only | 198 | +3.34% | 2.66 | +12.5% | −16.2% |
| | **announcements (now live)** | 201 | +2.88% | 2.27 | +10.1% | −21.0% |

- "As tested" repeats §10 closely (203 trades at +3.90%, 195 at +2.83%).
- The drift itself survives the better dates. Leaders with EAR ≥ 8% beat the
  market over 40 sessions by 5.6% (t 3.5) in 2017–22 and by 3.0% (t 3.1) in
  2022–26; as tested, by 6.8% (t 3.8) and 2.6% (t 2.5).
- The worst fall in 2022–26 is deeper, −21.0% against −17.5%, and nearer the
  sleeve's 25% latch.
- Differences of this size between the rows are mostly noise. The result is that
  the edge does not depend on the old dates, not that returns improve.
- §10's verdict stands: E1 is not confirmed. Its clean window (2014–17) was
  not re-run, and the shadow record decides.

NSE's announcements before mid-2020 carry their time in `an_dt` instead of
`exchdisstime`, and its wording changed for part of late 2022, when more
results fall back to the filing.
