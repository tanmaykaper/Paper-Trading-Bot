# Signal research — real NSE data, out-of-sample tested

All numbers come from the bot's own signal code run on free Yahoo data on
GitHub Actions (`.github/workflows/research.yml`). Every entry is at the next
bar's open, every exit is gap-aware, and Zerodha costs are charged on both
legs. Reproduce with `python -m nsebot.research.experiments` or
`python -m nsebot.research.event_study`.

## Round 1: Phase 2 signals (run 37261644396)

| Signal | Sample | Result |
|---|---|---|
| Swing breakout / thrust | 5,562 triggers, 255 symbols | Candidates per session: **8.6** (V2: 0). Excess vs the average stock at 5/10/20 days: **−0.29% / −0.32% / −0.25%**. Stop-or-15-day trade: 42% win, **−0.95%/trade**, Kelly **−0.10** |
| Intraday ORB + VWAP | 31 trades, 57 sessions | 23% win, **−0.51R**, longs 0 of 12 |

Verdict: the bot trades again, but neither signal makes money.

## Round 2: Phase 2b pre-registered experiments (run 37265316785)

- **History:** 14 Aug 2023 to 5 Oct 2026 (774 sessions, 254 symbols).
- **In-sample (IS):** up to 3 Jul 2025. **Out-of-sample (OOS):** everything after.
- Variants and acceptance rules were written down before the results were seen.
- **Only the OOS columns count as evidence.**

### Swing event strategies (₹15k per trade, CNC costs)

| Variant | IS n | IS net/trade | IS t | OOS n | OOS win | OOS net/trade | OOS t | OOS Kelly | Accepted |
|---|---|---|---|---|---|---|---|---|---|
| S1 breakout/thrust, 15-day time exit | 1,485 | −0.73% | −3.3 | 1,168 | 41% | −0.87% | −4.1 | −0.081 | no |
| S1t same, chandelier trail | 1,549 | −0.81% | −4.0 | 1,235 | 43% | −0.88% | −4.3 | −0.119 | no |
| S1t same, top 2/day | 412 | −1.23% | −3.1 | 384 | 41% | −0.47% | −1.0 | −0.046 | no |
| S2 breakout in weak tape, time exit | 160 | −1.33% | −2.3 | 215 | 43% | +0.11% | +0.2 | +0.065 | no |
| S2t breakout in weak tape, trail | 167 | −1.73% | −3.5 | 227 | 46% | +0.07% | +0.1 | +0.038 | no |
| S4a dip ≥ 5% in 3 days above EMA200, exit > EMA5 | 1,932 | +0.57% | +5.0 | 764 | 66% | +0.15% | +1.0 | +0.147 | no (t just under 1.0) |
| **S4b dip ≥ 8% in 3 days above EMA200, exit > EMA5** | **597** | **+1.53%** | **+6.5** | **168** | **64%** | **+0.69%** | **+1.8** | **+0.236** | **YES** |

### Swing rotation (₹50k book, integer shares, CNC costs)

| Variant | IS CAGR | IS Sharpe | OOS CAGR | OOS Sharpe | OOS maxDD | Accepted |
|---|---|---|---|---|---|---|
| Equal-weight liquid universe (benchmark, no costs) | +32.9% | 1.61 | −1.1% | 0.00 | −15.9% | — |
| Nifty 50 (benchmark) | +15.8% | 1.16 | −9.4% | −0.72 | −15.2% | — |
| R1 6-month momentum, top 5 | +0.1% | 0.16 | +12.8% | 0.54 | −22.0% | no |
| R2 6-month momentum, top 10 | +0.4% | 0.14 | +16.2% | 0.71 | −15.4% | no |
| R3 12-1 momentum, top 5 | −12.7% | −0.48 | +48.8% | 1.72 | −18.3% | no |
| R4 12-1 momentum, top 10 | −13.2% | −0.70 | +24.2% | 1.11 | −20.9% | no |
| R5 6-month momentum, top 5, above EMA200 | −1.7% | 0.10 | +14.9% | 0.60 | −22.1% | no |

Momentum rotation crushed the benchmark out-of-sample but lost to it badly in-sample (drawdowns of 37–45%, consistent with the late-2024 momentum crash in Indian mid caps). That is regime dependence, not a stable edge, so it fails the rule. It stays on the watch list.

### Intraday (₹50k notional, MIS costs)

**Low confidence:** Yahoo serves only about 59 days of 5-minute data.

| Variant | IS n | IS net/trade | OOS n | OOS win | OOS net/trade | Accepted |
|---|---|---|---|---|---|---|
| I1 ORB baseline | 16 | −0.46% | 29 | 48% | −0.09% | no |
| I2 ORB, range-opposite stop, to 14:00 | 16 | −0.51% | 31 | 52% | −0.10% | no |
| I3 VWAP pullback in trend | 11 | −0.38% | 15 | 53% | −0.06% | no |

No intraday edge has been shown. The OOS gross R is slightly positive, but every variant loses after MIS costs, and the samples are far too small to conclude anything either way.

## Round 3: full-engine backtest and attribution (runs 37289944455, 37291050170)

The deployed Phase 4 engine, run end to end on a ₹50k paper book from Jun 2024 to Oct 2026 (574 sessions), returned **−12.7%**. The max drawdown was −14.5%, over 187 trades with a 48% net win rate.

An attribution ladder runs the real `SwingEngine`, adding one deployed difference at a time. Run it with `python -m nsebot.research.attribution`.

| Variant | Trades | Avg notional | Net/trade (all) | Net/trade (OOS) | Book return / max DD |
|---|---|---|---|---|---|
| P0 parity: all signals, ₹15k fixed, no slippage / regime / breakers | 468 | ₹14,243 | +0.42% | **+0.74%** | — |
| P1 + 5 bps slippage and tick snapping | 468 | ₹14,250 | +0.32% | +0.64% | — |
| P2 + half-Kelly sizing and breakers | 262 | **₹3,051** | −1.05% | −0.40% | −17.2% / −19.1% |
| P3 + capacity (slots, sector, regime entry budget) | 202 | ₹3,478 | −0.84% | +0.15% | −12.9% / −15.9% |
| P4 = deployed (+ regime size dial) | 187 | ₹3,167 | −1.00% | −0.22% | −12.7% / −14.5% |
| P5 deployed, shallowest dip first | 187 | ₹3,048 | −0.90% | −0.32% | −10.5% / −14.5% |
| **C1: notional 20% of equity, ₹8k floor, 3% risk cap, no streak breaker, no size dial** | **183** | ₹9,115 | **+0.24%** | **+1.02% (t 2.1)** | **+6.7% / −18.7%** |
| C2 = C1 + loss-streak breaker | 28 | ₹9,274 | −0.29% | none (locked) | −1.6% / −5.4% |
| C3 = C1 + regime size dial | 47 | ₹8,741 | −1.31% | 4 trades | −11.0% / −14.1% |

What this shows:

1. **The engine is faithful.** At parity it reproduces the event study's out-of-sample result (+0.74% vs +0.69%).
2. **Position size collapse.**
   - Kelly sizing on 3×ATR stops, learning from net R, shrank CNC positions to about ₹3k.
   - At that size the flat DP charge plus STT cost about 1% per trade.
   - The resulting losses lowered the Kelly estimate, which shrank positions further. Gross P&L was about flat; net was −1%.
3. **The breaker deadlock.**
   - "Half size until the next win" sat below the ₹8k economic floor.
   - No trade could happen, so no win could reset it, and C2 never traded again.
   - Even without a floor, the streak breaker skips the rebound trades a dip-reversion strategy earns its money on.
4. **The regime size dial** pushed positions below economic size in weak markets. That is V2's regime gate by another route.

Phase 4b deploys C1. `tests/test_attribution.py` proves the deployed engine places exactly C1's trades. C1 was selected after seeing this data, so its +6.7% is in-sample by construction. The deeper drawdown than Nifty (−18.7% vs −14.5%) and the IS loss (−7.3%) are part of the result, not footnotes.

## Round 4: the smallcap-fund hurdle (run 37293283239)

The owner's target is to beat the best-performing smallcap funds. This round measures that bar on the full-engine backtest's exact window, **11 Jun 2024 to 5 Oct 2026**.

- **Funds:** every Direct-Growth smallcap fund with full history in the window, from mfapi.in's free NAV data. That is 25 active funds plus passive index funds.
- **Bot designs:** same universe, ₹50k book, Zerodha CNC costs, next-open fills.

| | Total | CAGR | Max DD |
|---|---|---|---|
| **Best active smallcap fund** (Motilal Oswal Small Cap, Direct) | **+45.6%** | **+17.7%** | −23.7% |
| Top quartile of 25 active funds | — | +11.8% | — |
| Median active fund (Quantum Small Cap) | +19.9% | +8.2% | −18.2% |
| Worst active fund | — | +0.7% | — |
| Nifty Smallcap 50 index funds | +15.7% | +6.5% | −25.0% |
| Nifty Smallcap 250 index funds | +7.0–7.7% | +3.0–3.3% | −26.2% |
| Bot: deployed C1, Phase 4b backtest (same window) | +6.9% | +3.0% | −18.7% |
| Bot: deployed C1 started on a longer history, measured on the same window | −4.2% | −1.8% | −24.0% |
| Bot: M2 12-1 momentum, top 5, Nifty > 200-day SMA | +15.7% | +6.5% | −26.0% |
| Bot: M1 same, top 10 | +10.6% | +4.4% | −29.3% |
| Bot: M3 6-month momentum, top 10, same filter | +1.5% | +0.6% | −28.6% |
| Bot: M4 12-1 momentum, top 10, no filter | +5.6% | +2.4% | −45.1% |
| Bot: B1 70% M1 + 30% C1 | +6.1% | +2.6% | −25.3% |

Findings:

1. **No bot design beats even the median active smallcap fund on this window.** The best fund beats every design by more than 11 points of CAGR. The best design (M2) only matches the passive Smallcap 50 index.
2. **The deployed engine's window return depends on its start date.** It reads +6.9% or −4.2% depending only on how much history the backtest started from, which changes position sizes and which slots are occupied when the window opens. Over this window it cannot be told apart from roughly flat.
3. The best fund is an ex-post maximum out of 25, and the market-filter variants were designed after seeing momentum's late-2024 crash. Both make the comparison *kinder* to the bot than it deserves, and the bot still falls short.
4. Every design in rounds 2–4 was selected on Aug 2023 to Oct 2026 data. **Daily history from before mid-2023 has never been used to choose anything.** It is the only clean place left to test whether any of these designs can beat smallcap funds.

## Round 5: untouched history, Jul 2018 to Jul 2023 (runs 37295540936, 37296721706)

Pre-registered in commit 569f52d before the run: frozen designs, return boosters and acceptance rules (`nsebot/research/phase5.py`). Rounds 1–4 never used data from before Aug 2023, so nothing below was chosen on this window. It covers the 2018–19 smallcap bear market, the COVID crash, the 2020–21 boom and the 2022 chop.

- **Universe:** 243 of 260 symbols resolved; 207 were trading by Jul 2018.
- **Book:** ₹50k, Zerodha CNC costs, next-open fills.
- **Benchmarks:** the 11 active Direct-Growth smallcap funds with full-window NAVs on mfapi.in.
- **Rules:**
  - *QUALIFIES* means CAGR above the median fund **and** beating it in at least 3 of the 5 July–June years.
  - *MEETS TARGET* means CAGR above the best fund.

| | Total | CAGR | Max DD | Years > median fund | Qualifies | Meets target |
|---|---|---|---|---|---|---|
| **Best active fund** (Quant Small Cap) | +260.8% | **+28.7%** | −46.7% | | | |
| Top quartile of 11 funds | — | +23.2% | — | | | |
| **Median active fund** (SBI Small Cap) | +171.2% | **+21.7%** | −33.8% | | | |
| Worst active fund | — | +11.9% | — | | | |
| Nifty 50 | +85.4% | +12.9% | −38.4% | | | |
| D1 deployed engine (S4b dip reversion) | −16.2% | −3.4% | −16.9% | 0/5 | no | no |
| D2 12-1 momentum, top 5, Nifty > 200-day SMA | +243.5% | +27.5% | −39.0% | 2/5 | no | no |
| D3 same, top 10 | +194.7% | +23.7% | −36.2% | 2/5 | no | no |
| **D4 12-1 momentum, top 10, no filter** | **+404.1%** | **+37.5%** | −37.5% | 4/5 | **yes** | **yes** |
| E1 dip, 33% × 3 slots | −17.3% | −3.7% | −19.5% | 0/5 | no | no |
| E2 dip on a 5% trigger | 0.0% | 0.0% | 0.0% | 1/5 | no | no |
| E3 60% D2 + 40% D1 | +139.6% | +18.8% | −33.4% | 1/5 | no | no |
| E4 D2 at 1.5×, 15%/yr financing | +329.8% | +33.3% | −56.6% | 2/5 | no | yes (CAGR only) |

Year by year, median fund vs D4: 2018–19 +2.5% vs +13.1%; 2019–20 −4.5% vs +3.9%; 2020–21 +90.3% vs +180.3%; 2021–22 +6.1% vs −3.6%; 2022–23 +36.3% vs +60.5%.

**Post-hoc diagnostics** (`phase5_diag`; these explain the result and change no design or rule):

| Design | Equity at window start | Floor binds below | First below floor | First 25% drawdown | Entries in window | Last entry |
|---|---|---|---|---|---|---|
| D1 | ₹44,535 | ₹40,000 | 2020-03-09 | 2020-03-09 | 70 | 2020-03-04 |
| E1 | ₹47,508 | ₹24,242 | never | 2021-12-20 | 179 | 2021-12-16 |
| E2 | ₹38,317 | ₹40,000 | 2018-02-05 | never | 0 | 2018-02-02 |

| | CAGR | Max DD | 18–19 | 19–20 | 20–21 | 21–22 | 22–23 |
|---|---|---|---|---|---|---|---|
| Equal-weight hold of the list's liquid names (no costs) | +24.0% | −38.0% | +7.3% | −4.9% | +93.0% | +1.6% | +46.9% |
| D4 minus that | +13.5 pts | | +5.8 | +8.8 | +87.3 | −5.2 | +13.5 |
| D2 minus that | +3.5 pts | | −18.3 | +2.6 | +100.5 | +2.0 | −15.9 |

Findings:

1. **Dip reversion fails on untouched data.**
   - D1 lost 4.9% in 2018–19 and 11.8% in 2019–20 over 70 trades. It then tripped the 25% drawdown latch in the COVID crash and never traded again.
   - E1 also lost money.
   - The S4b edge from rounds 2–3 (OOS t = 1.8) does not survive a different regime.
2. **The engine has a silent freeze.**
   - At 20% notional, the ₹8k "skip, never shrink" floor binds once equity falls below ₹40k, a 20% loss on ₹50k. From then on every signal is skipped, permanently.
   - E2 froze this way in Feb 2018 without ever reaching the 25% latch. It made no trades and raised no alert.
   - Live, this looks exactly like V2: it runs every day and opens nothing. The latch message also stamps the wall-clock date instead of the session date, so the raw Phase 5 report shows 2026-10-05.
3. **D4 is the only design that passes both pre-registered rules, but the evidence is weak.** This is the case the bias warning, written before the run, described.
   - A cost-free, equal-weight hold of today's list already beats the median fund (+24.0% vs +21.7%), so the list itself is doing much of the work.
   - D4's margin over that hold (+13.5 points, positive in 4 of 5 years) is the part that may be skill.
   - Even that margin is probably inflated: momentum concentrates in names that are in today's list *because* they went up.
4. **D4 failed in the period least affected by survivorship.**
   - Round 4 (Jun 2024 to Oct 2026, close to the date the list was drawn up) gave the same design +2.4% CAGR with a −45.1% drawdown, against +8.2% for the median fund.
   - Survivorship bias shrinks near the list date, and that is where D4 lost.
5. **The 200-day market filter hurt here.** D3, top 10 with the filter, made +23.7%; D4, top 10 without it, made +37.5%. The filter was added after seeing momentum's late-2024 crash, which makes it a fit to round-4 data, and it did not carry over.
6. **Taxes are not modelled.** Weekly rotation realises gains as short-term capital gains (15% during this window, 20% since Jul 2024), while a fund investor defers tax until redemption. That drag counts against every rotation design.

## Round 6: momentum without hindsight in the symbol list (Phase 5b, run 37298830698)

Pre-registered in commit 11a7a73 (`nsebot/research/phase5b.py`). Round 5's only passing design, D4, picked from today's 260-name list. Here the same design (**B4**) picks from every NSE-listed equity instead.

- **List:** NSE `EQUITY_L.csv`, series EQ, BE and BZ.
  - 2,614 symbols; all returned data.
  - 1,755 were ever eligible.
  - On 2 Jul 2018, 260 names were eligible, against 131 from the 260-name list. The median over the window was 411 per session.
- **Eligibility:** point-in-time, as in D4 (₹5 cr median traded value, price ≥ ₹50, 252 bars of history). Being in the list no longer depends on having grown big by 2026.
- **New fill rule:** no buy on a bar frozen at the upper circuit, no sale on a bar frozen at the lower circuit.
- **Still missing:** stocks delisted before today.

**Primary: untouched window, Jul 2018 – Jul 2023** (11 funds; median SBI Small Cap, best Quant Small Cap)

| | CAGR | Max DD | 18–19 | 19–20 | 20–21 | 21–22 | 22–23 | Years > median |
|---|---|---|---|---|---|---|---|---|
| Median active fund | +21.7% | −33.8% | +2.5% | −4.5% | +90.3% | +6.1% | +36.3% | |
| Best active fund | +28.7% | −46.7% | | | | | | |
| **B4 momentum, every NSE stock** | **+22.6%** | **−52.8%** | −14.8% | −1.4% | +133.0% | −14.4% | +66.9% | 3/5 |
| L4 same code, 260-name list (= D4) | +37.5% | −37.5% | +13.1% | +3.9% | +180.3% | −3.6% | +60.5% | 4/5 |
| Equal-weight hold, every NSE stock (no costs) | +18.5% | −43.6% | −1.3% | −10.6% | +89.3% | −3.0% | +43.9% | 1/5 |
| Equal-weight hold, 260-name list (no costs) | +24.0% | −38.0% | +7.3% | −4.9% | +93.0% | +1.6% | +46.9% | 3/5 |
| Nifty 50 | +12.9% | −38.4% | | | | | | |

**Secondary: Jul 2018 – Oct 2026** (median Kotak Small Cap +18.5%, best Quant Small Cap +24.5%)

| | CAGR | Max DD | 22–23 | 23–24 | 24–25 | 25–26 | Years > median (of 9) |
|---|---|---|---|---|---|---|---|
| Median active fund | +18.5% | −38.5% | +27.0% | +45.2% | +0.9% | +0.7% | |
| **B4** | **+30.2%** | −52.8% | +34.0% | +95.9% | +35.0% | +11.0% | 7/9 |
| L4 (260-name list) | +32.9% | −43.9% | +40.7% | +127.1% | −14.2% | +16.8% | 7/9 |
| Equal-weight hold, every NSE stock | +19.4% | −43.6% | +33.9% | +60.3% | +15.8% | +2.9% | 5/9 |

**Round-4 window, Jun 2024 – Oct 2026** (median fund +8.2%, best +17.7%):

| | CAGR | Max DD |
|---|---|---|
| B4 | +33.9% | −31.4% |
| L4 | +2.3% | −43.9% |
| Equal-weight hold, every NSE stock | +10.7% | |
| Nifty 50 | −1.3% | |

**Verdict (pre-registered): PASS.**
- Primary window: B4 made +22.6% against the median fund's +21.7% and beat it in 3 of 5 years, so it qualifies. Its full-span CAGR (+30.2%) is also above the median fund's (+18.5%).
- MEETS TARGET (above the best fund): **no** on the untouched window (+22.6% vs +28.7%), **yes** over the full span (+30.2% vs +24.5%).

Findings:

1. **The hindsight in the old list was worth about 15 points a year.** On the untouched window, the same momentum code made +37.5% on today's 260 names and +22.6% on every NSE stock. Equal-weight holds show the same effect: +24.0% vs +18.5%. Round 5's D4 result was mostly the list.
2. **What survives is real but thin on the clean window.**
   - B4 beat the median fund by 0.9 points a year there, which is within what the remaining delisting bias could plausibly account for.
   - Its margin over an equal-weight hold of the same stocks was +4.1 points a year.
   - It did not come close to the best fund.
3. **The strength is in the full span and the recent years.**
   - From 2023 to 2026, B4 beat the median fund every year, including the 2024–26 smallcap slump (+33.9% CAGR vs +8.2%).
   - That is the period with the fewest delistings, so the residual bias is smallest there.
   - It is not clean evidence, though. The momentum *family* was researched on 2023–26 data, even if B4 on this universe was never looked at.
4. **Drawdowns are much deeper than any fund's.**
   - B4's worst fall was −52.8%, against −33.8% for the median fund and −46.7% for the best.
   - It lost 14–15% in 2018–19 and 2021–22, years the median fund made money.
   - The deployed 25% drawdown latch would have stopped B4 in its first bad year. A momentum sleeve needs a drawdown policy chosen for it.
5. **Not modelled:**
   - **Tax:** short-term capital gains on weekly rotation.
   - **Spread at the open:** ignored because orders are assumed to fill in NSE's pre-open call auction at the opening price.
   - **Partially locked circuit days:** only bars locked all day are blocked.

## Round 7: the live momentum engine replayed on real history (run 37304737290)

`nsebot/research/momentum_replay.py` runs the deployed `MomentumEngine`, session by session, over the round-6 universe (every NSE-listed stock, 1,755 ever eligible) from 11 Jul 2017. It uses the live paper broker: 5 bps slippage, tick snapping, sizing on the close, and no look-ahead on circuit locks. The result is compared with the research simulator's B4 curve.

| | Research B4 | Live engine |
|---|---|---|
| CAGR, untouched Jul 2018 – Jul 2023 | +22.6% | **+28.9%** |
| CAGR, Jul 2018 – Oct 2026 | +30.2% | **+34.9%** |
| Max drawdown | −52.8% | −50.5% |

| | 18–19 | 19–20 | 20–21 | 21–22 | 22–23 | 23–24 | 24–25 | 25–26 |
|---|---|---|---|---|---|---|---|---|
| Research B4 | −14.8% | −1.4% | +133.0% | −14.4% | +34.0% | +95.9% | +35.0% | +11.0% |
| Live engine | −7.2% | +6.5% | +152.4% | −2.7% | +23.3% | +101.2% | +24.5% | +15.5% |

The live engine ran cleanly through 8 years of real data:
- 455 rebalances and 288 completed round trips, with ₹19,615 in costs.
- 5 orders not filled (circuit locks, no trade that day, cash) and 15 sales deferred.
- 3 rebalances skipped as data faults.

**The live engine did better than the research curve, which frictions alone cannot explain.** The synthetic tests show the two code paths are identical once slippage, tick snapping and close-day sizing are removed, so the gap comes from how real data differs:
- **Calendar:** the simulator counts "every 5 sessions" on the union of all stocks' trading days, while the engine counts on the Nifty index's sessions. Any date where the two calendars disagree shifts which day the rebalances land on.
- **Live-data rules:** a holding with no bar that day is kept, data-fault rebalances are skipped, and locked buys leave the slot empty.

A 10-stock momentum book is path-dependent. Round 8 measures the timing effect and shows it explains the whole gap.

## Round 8: how much is rebalance timing? (run 37307117354)

Post-hoc diagnostic (`nsebot/research/momentum_phase.py`). A rebalance every 5 sessions has 5 possible phases; which one a run gets depends on its first day and on the calendar it counts on. This reruns the research simulator's B4 at all 5 phases, on both calendars.

The calendars differ on just **5 dates**: stock bars on days that aren't Nifty sessions, including the Diwali muhurat sessions of 27 Oct 2019 and 14 Nov 2020 and New Year's Day 2018 and 2019. That is enough to shift every later rebalance day.

| Calendar | Phase | CAGR, untouched Jul 2018 – Jul 2023 | CAGR, Jul 2018 – Oct 2026 | Max DD |
|---|---|---|---|---|
| Union of stock days (rounds 5–6) | +0 (round 6's run) | +22.6% | +30.2% | −52.8% |
| | +1 | +32.3% | +37.7% | −52.2% |
| | +2 | +32.6% | +35.5% | −50.5% |
| | +3 | +28.3% | +33.8% | −48.7% |
| | +4 | +28.7% | +32.3% | −49.7% |
| Nifty sessions (live engine's calendar) | +0 | +29.0% | +34.6% | −51.4% |
| | +1 | +26.5% | +34.1% | −52.8% |
| | +2 | +31.2% | +34.4% | −51.2% |
| | +3 | +24.0% | +30.9% | −51.2% |
| | +4 | +27.1% | +31.5% | −51.1% |

Findings:

1. **The round-7 gap is timing, not code.** On the same calendar and phase, research B4 made +29.0% / +34.6%, and the live engine replay made +28.9% / +34.9%. Live frictions (slippage, ticks, close-day sizing, the live-data rules) cost between nothing and a few tenths of a point.
2. **Round 6's figure was the unluckiest of the ten runs.** Across all 10, B4's CAGR on the untouched window ranges **+22.6% to +32.6% (median about +28%)**. Over 2018–26 it ranges **+30.2% to +37.7% (median about +34%)**. Worst drawdowns are −48.7% to −52.8%, all inside the 55% latch.
3. **Against the funds:**
   - Every run beats the median smallcap fund on both windows (+21.7% untouched, +18.5% full span).
   - Every run beats the best fund over 2018–26 (+24.5%).
   - On the untouched window, beating the best fund (+28.7%) is about a coin flip that depends on timing: 4 of 10 runs beat it outright and 1 ties.
4. **This is a noise measurement, not a choice.** No phase is "picked": the live book gets whatever phase its start date gives it. The honest expectation is the spread, not any single run.
5. **Caveats from rounds 6–7 still apply:** stocks delisted before today are missing, tax is not modelled, and dividends are not credited in the paper ledger.

## Round 9: diagnosis of the first live weeks (run 40735738159)

Post-hoc and exploratory (`nsebot/research/diagnosis.py`), written after the live book fell 6.97% in its first 16 sessions. The full write-up, with live-trade forensics and the ranked fixes, is in [`docs/DIAGNOSIS.md`](DIAGNOSIS.md).

1. **The live momentum loss is mostly accounting plus the market.**
   - BHAGYANGR's demerger into Tieramet (record date 8 Oct 2026) was booked as an 89% loss.
   - With its value kept across the gap, the sleeve made −4.6% from 5 to 28 Oct, against −5.1% for an equal-weight hold of the 971 eligible stocks.
   - 19% of B4's 16-session stretches since 2018 were as bad or worse.
2. **Corporate-action gaps are rising, but haven't touched the research.**
   - Sessions that open and close 30%+ under the previous close: 44 since 2017, 16 of them in 2025 alone.
   - B4's backtest held none, and adjusting for them moves its CAGR by under 2 points.
3. **Raw 12-1 is the best of the scores tested on NSE data.**
   - Forward one-month excess return rises with 12-1: +1.35% a month for names up 200%+.
   - Its top 10 beat the eligible average by 1.9% a month on the untouched window.
   - Every alternative tested picks a worse 10 from B4's own top 30: volatility-adjusted, NSE-style composite, frog-in-the-pan smoothness, 52-week high, low volatility and low max-gain.
4. **One variant is worth a forward test: no buys within 63 sessions of a 15%+ single-day gain (V4).**
   - It beat B4 at 4/5/5 of the rebalance timings (untouched / full / recent), with a −50.4% worst drawdown against −53.6%.
   - It still helps at a 10% threshold and fades at 20%.
   - Its gain is concentrated in 2023–26, and it was the best of 11 designs tried, so it goes to a pre-registered shadow test, not deployment.
5. **B4's profile, as a holder lives it.**
   - 53% of round trips win; payoff 2.6; the best tenth of trades carry all the profit.
   - Half of all sessions are spent 20%+ below the previous peak.
   - 28% of 252-session windows lose money.

## Round 10: building the one momentum book for a 3–5 year horizon (run 41625574317)

Pre-registered in commit 0c93565 (`nsebot/research/growth.py`) before any result was seen.

**Why.** The owner chose growth over hit rate and consistency, so the whole ₹1.5L book moves into the momentum sleeve. The question is how to build that book.

**Design.**
- **Designs:** top 5, 7, 10 or 15, each with B4 alone or with V4 (no buy within 63 sessions of a 15%+ one-day gain). Eight in all.
- **Book:** ₹1.5L, corporate-action-adjusted prices, all 5 rebalance phases.
- **Measures:** rolling 3- and 5-year CAGRs from every 21st session since Jul 2018.

**Rule.**
1. Drop any design deeper than the 55% latch.
2. The highest median 3-year CAGR wins.
3. It replaces B4 top 10 only if it is 2+ points better *and* beats it at 3+ of 5 phases on the untouched window.

| Design | Median 3-yr CAGR | 10th pct 3-yr | Worst 3-yr | Median 5-yr | Worst 5-yr | Worst max DD | Untouched phases beating B4 top 10 |
|---|---|---|---|---|---|---|---|
| B4 top 5 ⛔ | +27.4% | +13.4% | −2.7% | +28.4% | +3.5% | −65.4% | 1/5 |
| B4 top 7 ⛔ | +37.0% | +22.9% | +11.1% | +38.1% | +11.4% | −66.3% | 1/5 |
| **B4 top 10 (deployed)** | **+40.7%** | +27.8% | +14.3% | +39.4% | +15.4% | −53.4% | — |
| B4 top 15 | +40.1% | +29.9% | +18.3% | +40.9% | +21.1% | −51.3% | 3/5 |
| V4 top 5 ⛔ | +36.8% | +19.8% | −1.7% | +34.5% | +9.0% | −68.3% | 1/5 |
| V4 top 7 ⛔ | +41.7% | +30.7% | +20.1% | +42.1% | +19.0% | −59.5% | 3/5 |
| V4 top 10 | +45.3% | +32.4% | +23.0% | +44.9% | +25.4% | −50.4% | 2/5 |
| V4 top 15 | +45.6% | +31.7% | +23.5% | +45.0% | +26.8% | −51.7% | 2/5 |

_⛔ deeper than the 55% latch: out under rule 1._

**Verdict (pre-registered): B4 top 10 stays.**
- V4 top 15 had the highest median (+4.9 points) but beat B4 top 10 at only 2 of 5 phases on the untouched window, so rule 3 fails.
- V4 is wired into the engine (`MomentumConfig.max_jump`), with a test that the live filter trades what the research measured, but it is off.

Findings:
1. **Concentration doesn't pay.**
   - 5 or 7 names made *less* at the median than 10, or barely more.
   - They fell 59–68% at worst, deep enough that the latch would have stopped their buying at the bottom.
   - A 10-stock book is near the top of the curve.
2. **V4's lead is a 2023–26 effect.** It is ahead on every rolling measure because most windows include those years, and level with B4 on the untouched window. A forward test decides it: re-run `study=growth` or `study=diagnosis` after 6–12 months and compare the two from Nov 2026 on.
3. **What ₹1,50,000 became in B4 top 10:**
   - **3 years:** worst ₹2.24L, median ₹4.17L, 90th percentile ₹5.07L.
   - **5 years:** worst ₹3.07L, median ₹7.88L, 90th percentile ₹13.0L.
   - These are upper bounds: delisted stocks are missing, 2018–26 held an exceptional smallcap boom, the windows overlap heavily, and tax isn't charged.

## Round 11: building the book to show results inside 2–3 years (run 45157238499)

Pre-registered in commit 999dc96 (`nsebot/research/fast.py`) before any result was seen.

**Why.** The owner (Nov 2026) wants to study the paper book for at most 6 months, then trade it with real money for growth that is plainly visible within 2–3 years. Rounds 9–10 had already tested the score, buy filters, monthly rebalancing and book size. This round tests the levers that were left, one change at a time from B4 top 10, judged on **rolling 2-year CAGR**.

**Rule.**
1. Drop any design deeper than the 55% latch.
2. The highest median 2-year CAGR wins.
3. It replaces B4 top 10 only if it is 3+ points better, its 10th-percentile 2-year CAGR is no worse, *and* it beats B4 at 3+ of 5 phases on the untouched window.
4. A margin winner stays off the paper book until MTF eligibility is modelled.

| Design | Median 2-yr CAGR | 10th pct 2-yr | Worst 2-yr | 2-yr windows losing | Median 3-yr | Worst max DD | Untouched phases beating B4 | 6-month windows ahead of market |
|---|---|---|---|---|---|---|---|---|
| **B4 top 10 (deployed)** | **+37.0%** | **+6.5%** | −4.7% | 2% | +40.2% | −53.2% | — | 55% |
| F1 6-1 momentum | +43.0% | −1.1% | −19.1% | 11% | +39.9% | −49.5% | 5/5 | 58% |
| F2 rebalance every 2 sessions | +35.3% | +6.3% | −6.8% | 3% | +37.7% | −51.4% | 2/5 | 57% |
| F3 hold band 2N ⛔ | +38.4% | +6.5% | −6.1% | 4% | +40.4% | −56.3% | 4/5 | 56% |
| F4 volatility-targeted | +30.9% | +2.2% | −9.1% | 7% | +33.6% | −53.7% | 0/5 | 49% |
| F5 volatility-targeted, up to 1.5x margin ⛔ | +35.0% | −0.6% | −16.4% | 11% | +35.8% | −59.3% | 0/5 | 44% |
| F6 constant 1.3x margin ⛔ | +41.6% | +1.9% | −11.5% | 8% | +45.8% | −65.5% | 5/5 | 54% |

_⛔ deeper than the 55% latch: out under rule 1. Volatility target 26.6% a year. "Market" is an equal-weight hold of every eligible NSE stock._

**Verdict (pre-registered): B4 top 10 stays.**
- F1 (6-1 momentum) had the highest median, +6.0 points, and beat B4 at all 5 untouched phases. But its 10th-percentile 2-year CAGR was 7.6 points worse and 11% of its 2-year windows lost money against 2% for B4, so rule 3 fails.

Findings:
1. **Faster signals buy a higher median with a fatter left tail.** For an owner who wants results that are *clearly* visible in 2–3 years, that is the wrong trade: B4's worst 2-year window lost 4.7%, F1's lost 19.1%.
2. **Volatility targeting cuts returns here**, as the 200-day market filter did in round 5. It de-risks after the crashes momentum then recovers from.
3. **Margin breaches the latch.** 1.3x on margin fell 65.5% at worst. It also could not be done: MTF covers broker-approved stocks only, never series BE or BZ, which hold half of B4's names.
4. **Trading faster or holding tighter adds nothing.** Rebalancing every 2 sessions made less; selling below rank 20 made 1 point more and fell 56%.
5. **What ₹1,50,000 became in B4 top 10:**
   - **2 years:** worst ₹1.36L, 10th percentile ₹1.70L, median ₹2.82L, 90th percentile ₹4.81L.
   - **3 years:** worst ₹2.24L, 10th percentile ₹3.09L, median ₹4.13L, 90th percentile ₹5.13L.
   - The same upper-bound caveats as round 10 apply.
6. **A live record can't prove the edge in a useful time.** The book's monthly excess over the market has an information ratio of 0.54, so a live record needs about 14 years to show it at t = 2. The decision to trade real money has to rest on the backtest, the engine's fidelity to it, and the owner's tolerance for the drawdowns.

## The 6-month checkpoint (run 45157243085)

Pre-registered in the same commit (`nsebot/research/checkpoint.py`), before the data it judges exists. It runs on the 1st of every month and gives its verdict on or after **31 May 2027**.

**Rule.** Real money goes on the deployed design when all of these hold:
- the live time-weighted return since 5 Oct 2026 is within 5 points of the research replay from the same first decision;
- the 55% latch has not tripped;
- no holding has sat flagged as a suspected corporate action for more than 10 sessions.

The live return against the market is reported but is **not** a condition. V4 switches on at the checkpoint only if it leads B4 at 4+ of 5 phases from 3 Nov 2026 by a median of 3+ points.

**Today (data to 20–23 Nov 2026):**

| | |
|---|---|
| Live sleeve, time-weighted | −9.6% |
| Research replay of B4 from 5 Oct | −8.2% |
| **Gap** | **−1.4 points: the bot does what the research says** |
| Equal-weight hold of every eligible stock | −1.1% |
| V4 against B4 from 3 Nov | ahead at 5 of 5 phases, median +1.7 points (bar: 4 of 5 and +3) |

**What a stretch of results says about B4** (every start since Jul 2018, all 5 phases):

| Stretch | Ahead of the market | Lost money | Median lead |
|---|---|---|---|
| 6 months | 55% | 34% | +2.6% |
| 12 months | 63% | 27% | +8.9% |
| 24 months | 74% | 3% | +31.2% |

A working B4 is behind the market after 6 months almost half the time, so 6 months of returns cannot say whether it works. The checkpoint tests what 6 months *can* show: that the live bot trades the research design faithfully.

**Round 10 re-run (run 45157247577).** On data to 23 Nov, V4 top 15 now beats B4 top 10 at 3 of 5 untouched phases (2 of 5 on 3 Nov) with +5.8 points of median 3-year CAGR, so round 10's rule would now pass. Nothing was switched:
- The untouched window is 2018–23 and gained no data; the flip comes from small revisions to the universe and to Yahoo's history. A verdict that moves on revisions is on a knife-edge.
- Re-applying a rule until it passes is optional stopping. Round 10 said V4 would be decided by a forward test on data from Nov 2026 on, and the checkpoint now sets that bar.
- Waiting costs little: if V4's lead is real, 6 months of it is worth about 2% of the book.

## Round 12: the swing revival walk-forward (run 48715731614)

Pre-registered in `nsebot/research/swing_wf.py` and committed before the run; details and every table are in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md).

- **Design.** S5 pullback-reversal, a successor to S4b that waits for a reversal bar on rising volume and holds 2–10 sessions under a trailing stop. It was run through the live engine on the live 260-name list (U1) and on 1,755 liquid NSE names (U2), Jul 2018 to Dec 2026, with Zerodha charges and 5 bps slippage a side.
- **S5 has no edge.** On U1: 239 trades, 38% winners, profit factor 0.57, mean −0.18R (t = −2.5), −₹11,816 on ₹50,000. On U2 it is worse: profit factor 0.24, t = −5.6.
  - It was negative in 7 of 8 July–June folds. Even 2021–22 made ₹1,425 at a negative mean R.
  - The gross result was negative before any charges.
  - Stop ±0.5 ATR and 15 bps slippage changed nothing.
- **Gate.** Failed 6 of 7 rules. Swing stays in shadow and gets no capital.
- **The governor, as specified, is expensive with momentum.** Killed on 8 Oct 2018 at the ₹1,32,000 hard floor, the FULL book ends at ₹1,33,954, against ₹10,26,891 without the governor.
  - It killed in 3 of 8 folds, and beat the ungoverned book in 1 of 8.
  - Limited to halting swing only, it costs nothing: ₹10,38,332.

## Round 13: the swing lab, discovery only (runs 48792210532, 48795979332)

`nsebot/research/swing_lab.py` and `swing_lab2.py`, each committed before it ran. The data was cut at 30 Jun 2022 and Jul 2022 onward stayed sealed. Every company listed by then was fetched (1,712; 100% returned). Details are in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md) §6.

- **Why swing loses here.**
  - S5's trigger fires after the bounce: 10 sessions later the stock trails the market by 1.2% (t −3.7).
  - A CNC round trip costs 0.48–0.54%. No 10-session drift outside momentum leaders is that large: leaders +0.58% over the market (t 8.7); breakouts, 52-week highs, gaps and short-term winners zero or negative.
  - S5's dead-trade exit closed 372 of its 520 trades for −₹19,090.
- **The fix is the hold.** Leader setups earn more the longer they are held. Pullback: +0.82% a trade at 10 sessions, +3.19% at 30. Trailing exits stay flat as the hold lengthens.
- **Selected mechanically (R1–R5 plus neighbour plateau): L1.** A top-10% 12-1 leader touching EMA-20, with the market filter, a 2.5 × ATR stop, out after 30 sessions.
  - 200 trades, +3.19% net a trade (t 2.46).
  - Both halves positive; sleeve CAGR +10.5%, max DD −17.8%.
  - 60 configurations were tried, so t 2.5 is weak evidence.

## Round 14: L1's sealed holdout (run 48803616550)

`nsebot/research/swing_holdout.py`, committed before any post-Jun-2022 bar was looked at, run once through the live SwingEngine. Jul 2022 – Dec 2026, every one of the 2,648 symbols on today's list, Zerodha charges, 5 bps slippage. Details in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md) §7.

- **PASS on all six rules.**
  - 192 trades, 45% won, PF 1.44, +3.08% net a trade, t 2.13.
  - +2.91% a trade at 15 bps.
  - Max DD −21.3%, CAGR +13.5% on the ₹50,000 sleeve.
  - The lab's replica: +2.04% a trade (t 1.63).
- **But the edge is concentrated.** +₹33,280 before Jul 2024, +₹412 after (108 trades): 2024–25 −1.3%, 2025–26 +2.1%.
- **It does not beat momentum in the short run** (defined before the run).
  - 63-session median +1.3% against momentum's +11.1%.
  - Its worst decile is better: −6.7% against −13.7%.
  - Momentum ₹1L + L1 ₹50k: 40.0% CAGR, −28.8% DD, Sharpe 1.60, against momentum alone at 46.0%, −33.2%, 1.51.
- **1.5% risk did worse** (+10.6% CAGR). The 5% total-risk cap leaves room for about three positions at that size.

## Round 15: the published swing-trader setups (run 48813859936)

`nsebot/research/swing_lab3.py`, committed before it ran. Kullamägi breakouts and episodic pivots, Minervini's trend template + VCP, Raschke's Holy Grail, Connors' RSI-2 and Bonde's momentum bursts, built from their published rules. Each was paired with the traders' management (half sold on day 3, breakeven stop, EMA-10/20 trail) or a plain 30-session hold: 32 configurations. Discovery Jul 2017 – Jun 2022, then the selected design alone on Jul 2022 – Dec 2026. Details in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md) §8.

- **Gap-ups and bursts reverse.** Episodic pivots trailed the market by 4.2% over 40 sessions; momentum bursts by 0.25%.
- **RSI-2's bounce is real but smaller than a round trip.** It won 58% of trades and still lost 0.14–0.19% a trade.
- **The traders' profit-taking cuts the winners.** VCP's average winner fell from 2.3R to about 1R.
- **Selected: VCP, 30-session hold, market filter.** 189 trades, +4.24% a trade (t 2.86), every neighbour positive.
- **Confirmation: FAIL** (t 1.32; second half −₹1,367). 163 trades, +1.60% a trade, CAGR +7.4%. It earned in 2022–24 and stalled after, like L1.

## Round 16: concentrated leader rotation under the swing risk rules (run 48818780499)

`nsebot/research/swing_lab4.py`, committed before it ran. Five of the top-ranked names (3-month, 6-month, or 1/3/6-month composite strength), rotated weekly, each sold when it leaves the top 15. Every position has an ATR stop and is sized to 1.5% risk, at most 20% of the sleeve: 9 configurations.

- **Nothing passed.** Every design fell 32–50% and none reached t 2.
- The best, a 6-month rank with a 2.5 ATR stop, made +36.5% a year against momentum's +32.5% on the same window. But it fell 40.8%, and its median quarter was +4.0% against momentum's +7.5%.
- Stops on these names barely cut the drawdown (most sit at the 10% cap). Chandelier trails cut the winners.

## Round 17: post-results drift, dated by NSE (runs 48844233968, 48849973331)

`nsebot/research/earnings_lab.py` and `earnings_confirm.py`, each committed before it ran. Every results filing (to the second) and results board meeting from NSE's APIs: 21,609 results in discovery and 26,223 after, covering 98–100% of eligible names. EAR is the two-session excess reaction (day 0 and day 1); the buy comes at the day-2 open. Details in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md) §9.

- **Discovery:** leaders with EAR ≥ +8% beat the market by 6.85% over 40 sessions (t 3.81); reactions under −8% kept falling. No trading design passed: the best made +7.67% a trade, but on 69 trades (R1 needs 100).
- **Confirmation of that one effect on Jul 2022 – Dec 2026: PASS.** +2.76% over 40 sessions, t 2.57, 357 events, both halves positive, strongest after mid-2024.
- **Traded on its own it earns little.** +0.99% a trade (t 0.52), CAGR +2.3%. Stops hit 54% of trades in the noisy days after results.

## Round 18: the earnings book — the drift held as a broad book (run 48942219951)

`nsebot/research/earnings_book.py`, committed before it ran. The same entry as round 17, held as 10–15 small positions with a stop 15–20% away (at most 1.5% of the sleeve lost per stop). Selected on 2017–22; checked on Jul 2012 – Jun 2017, a window no study had used. Details in [`docs/SWING_REVIVAL.md`](SWING_REVIVAL.md) §10.

- **Selection:** leaders top 30%, EAR ≥ 4%, 10 slots, stop 15%, hold 40. 203 trades, +3.90% a trade (t 2.48), CAGR +13.1%, drawdown −24.9%; all ten neighbours positive.
- **Clean check: not confirmed.** −0.67% a trade on 55 trades (t −0.38). The window effectively began in Jun 2014 (too few scored names before), had too few trades to judge, and was poor for momentum too (+4.2% a year).
- **2022–26 (already seen):** +2.83% a trade on 195 trades, CAGR +11.2% against the 69-trade design's +2.3%. Momentum made +46.3%.

## Round 19: fifteen names and a latch that lifts itself (22 Dec 2026)

**Post-hoc, and deployed on the owner's decision.** Unlike rounds 6–18 this was not pre-registered: about 75 configurations were tried on 2008–2026 data for all listed symbols, with eligibility on the prices and turnover visible each day. Delisted stocks are missing. Full tables: [`REVIEW_2026-12.md`](REVIEW_2026-12.md) §2–3.

- **15 names, still selling below rank 30.** After 30 bps slippage and tax, 2010–26: 24.3% a year against 21.2% for 10 names; worst drawdown −57% against −62%; 10% of 2-year stretches lost money against 16%. The gain comes from 2018 on; 2010–18 was about level.
- **Buys must rank in the top 30, with cash for half a slot.** Return level within noise; tiny or out-of-band buys fell from 10% to 1%. Without it the switch would fill the five new slots with single shares.
- **Nothing is trimmed at the switch.** The new slots fill as sales free cash: 13 or more names after about 3 months at the median, 9 months at the 90th percentile. Trimming at once led by 1.1 points over the next year on average before tax, and was ahead in 58% of 270 overlapping cases: too weak to add partial sales for.
- **The 55% latch lifts itself after 21 sessions,** with the drawdown restarted from that day. In the 15-name runs that tripped, that kept 95–104% of the wealth of a book without a latch; a latch nobody lifted kept 11–18%.
- **The checkpoint's conditions are unchanged.** Its replay switches from 10 to 15 names on the session the live book did (`designs` in state.json). A latch trip still counts after the file removes itself (`trips`). V4's test stays on 10 names, as registered.
- **Check on real prices,** Jan 2024 – Dec 2026: live engine +109%, simulator +104%, daily-return correlation 0.99.

## What the evidence supports

1. **Swing: S4b dip reversion is not proven, and round 5 points negative.**
   - Rounds 2–3 found it the only variant to pass out-of-sample. Its edge grew with dip depth (S4a +0.15% → S4b +0.69% OOS) and it held up while Nifty fell.
   - On untouched 2018–2020 data it lost money (D1 −4.9%, then −11.8%) and froze.
2. **Honest uncertainty on S4b:**
   - The OOS 95% interval was already about **−0.06% to +1.44%** per trade (t = 1.8), and round 5 sits at the bad end of it.
   - Keep it running only as a paper experiment, and only once the floor freeze (round 5, finding 2) is fixed.
3. **Intraday: run at the sizing floor** as live data collection. The bot's own trades move the Kelly estimate; aggressive sizing has to be earned first.
4. **Kelly priors use the OOS numbers** (the weaker half), never the IS numbers.
5. **Swing sizes by notional with an economic floor, not by Kelly** (round 3). Kelly on the bot's own results is reported every run and raises a warning when negative on 60+ trades. It never becomes an automatic state the book can't trade its way out of.
6. **Honest expectation for swing:** dip reversion is roughly flat to negative across regimes. Forward paper trading is the remaining test.
7. **Against the owner's smallcap-fund target:**
   - Round 4: nothing qualified.
   - Round 5: D4 passed, but on a list built with hindsight.
   - Round 6: the same momentum design on **every NSE stock** (B4) passes the pre-registered rule.
   - Round 8 shows that test's run was its unluckiest rebalance timing. Across all 10 timings:
     - Untouched 2018–23: +22.6% to +32.6% CAGR, against +21.7% for the median fund and +28.7% for the best.
     - 2018–26: +30.2% to +37.7%, against +18.5% for the median and +24.5% for the best.
     - Worst drawdowns around 50%.
   - Round 7: the live engine reproduces the research within a few tenths of a point on real data.
   - Expect to beat the median smallcap fund, plausibly the best one, with drawdowns near 50%.
   - It runs live on paper from 5 Oct 2026 with its own 55% latch (self-lifting since round 19). Forward results are the remaining test.
8. **From 3 Nov 2026 momentum is the whole book.**
   - Intraday and swing are retired (round 9 and docs/DIAGNOSIS.md).
   - Round 10 re-tested the book's size and the V4 filter for a 3–5 year horizon and kept B4 top 10 unchanged.
   - Round 19 moved it to 15 names with the same rank-30 exit: post-hoc evidence, the owner's decision.
9. **Nothing tested since makes it faster or more aggressive without a worse left tail.**
   - Round 11 tried 6-1 momentum, faster rebalancing, a tighter hold band, volatility targeting and margin; B4 top 10 stays.
   - Six months of live returns can't settle whether it works: a working B4 trails the market over 6 months 45% of the time.
   - The 6-month checkpoint (31 May 2027) tests whether the live bot trades the research design faithfully, and decides V4 on forward data. On 20 Nov the live book was within 1.4 points of the research replay.
10. **Swing stays out of the book (round 12).**
   - S5, the pullback-reversal redesign, lost money after costs in 7 of 8 years and on both universes; the pre-registered gate failed.
   - It runs only as a shadow sleeve on notional capital, to build the dated sentiment log that no archive provides.
   - A book-level kill switch that also halts momentum buys turns momentum's ordinary drawdowns into permanent halts (round 12). Limiting it to new swing entries costs nothing.
11. **L1 is the first swing design with out-of-sample evidence, and it is modest (rounds 13–14).**
   - It passed a sealed holdout, but made almost nothing after mid-2024 and earns a fraction of momentum's short-run return.
   - It replaces S5 in the shadow sleeve (paper, ₹50,000 notional).
   - Capital waits for ≥ 40 forward trades with a positive mean, and then the owner's decision.
12. **The published trader setups and faster leader rotations don't beat momentum here (rounds 15–16).**
   - 101 swing configurations across four rounds. What earns is the strongest stocks (6–12-month relative strength), bought only while the market is above its 50-day average and held for weeks.
   - Early profit-taking, gap and burst chasing, oversold bounces and fast rotation all cost money after charges.
   - That is the momentum engine's design. A swing sleeve built the same way makes money, but less, because 1%-risk sizing keeps part of it in cash.
13. **Post-results drift is real on NSE, and it is the only confirmed edge that comes from new information rather than price history (round 17).**
   - Leaders whose results drew a +8% reaction beat the market by about 2.8% over the next 40 sessions out of sample (t 2.6). Bad reactions keep falling.
   - As a standalone sleeve with tight stops it earns little, because the days after results are noisy and stops get hit.
   - Held as a broad book with wide stops (round 18), it earned about +11% a year on 2022–26 against +2.3% for the tight-stop version, but it failed its clean check on 2014–17 and still made well under half of momentum.
