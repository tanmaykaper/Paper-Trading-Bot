# nsebot — NSE paper trading on free data

<!-- progress:start — drawn by scripts/progress.py after every bot run; edits here are overwritten -->
## How the money is doing

**₹1,30,145 in your pocket**, from ₹1,50,000 put in on 5 Oct 2026 (−13.24%), at the close on 30 Dec 2026.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/progress/chart-dark.svg">
  <img alt="Line chart of the money in your pocket after charges and tax, from ₹1,50,000 on 5 Oct 2026 to ₹1,30,145 on 30 Dec 2026." src="docs/progress/chart-light.svg">
</picture>

That is what the three bots' paper trades would have left you with as real trades, had you sold everything at that close: after Zerodha's charges and slippage on every trade, the cost of selling the open positions, and income tax on the profit.

| Bot | Since | Value | Return | Change on 30 Dec | Closed trades | Open now |
|---|---|---|---|---|---|---|
| Momentum | 5 Oct 2026 | ₹1,30,513 | −14.99% | −₹6,558 | 6 | 11 |
| Swing (retired; its paper test is below) | 5 Oct 2026 | ₹0 | +3.36% | ₹0 | 4 | 0 |
| Intraday (retired) | 9 Oct 2026 | ₹0 | −11.84% | ₹0 | 75 | 0 |
| **All three** | | **₹1,30,513** | **−12.99%** | −₹6,558 | 85 | 11 |
| Selling the open positions | | −₹368 | | | | |
| Tax on the profit | | ₹0 | | | | |
| **In your pocket** | | **₹1,30,145** | **−13.24%** | | | |

<sub>Value is cash plus open positions at the close, after the charges already paid. A bot's return is time-weighted, so money moved between bots counts as neither profit nor loss; a retired bot's cash moves to momentum once it is flat (state/sleeves.json). Tax is 20.8% on delivery profits (short-term capital gains) and 31.2% on intraday profits (speculative income at the top slab); a loss pays none. Dividends and tax-year boundaries are not modelled. Updated by each bot after its run.</sub>

**Separate paper test, not in the total above.** It trades its own notional money; none of it moves to or from the book.

| Test | Since | Put in | Value | Return | Last change | After selling and tax | Closed trades | Open now |
|---|---|---|---|---|---|---|---|---|
| Earnings swing (E1) | 11 Dec 2026 | ₹50,000 | ₹50,000 | 0.00% | ₹0 on 31 Dec | ₹50,000 | 0 | 0 |
<!-- progress:end -->

A lean NSE trading engine with three modes that share one risk core. **Since 3 Nov 2026 the whole book runs one of them, momentum**; the other two were retired ([`state/sleeves.json`](state/sleeves.json)) and handed their cash to it. **Since 11 Dec 2026 swing runs again as a shadow sleeve** on ₹50,000 of notional capital outside the book, with sentiment as confluence and veto and a book-level risk governor.
- Since 12 Dec 2026 its design is E1, the earnings swing: buy a momentum leader the morning after its quarterly results drew a strong reaction, and hold up to 40 sessions. A daily feed reads companies' results announcements and filings from NSE.
- It trades its own ₹50,000 of paper money, separate from the book, and its returns have their own table above. Momentum runs exactly as before.
- E1 made +2.83% net a trade on 2022–26 but failed its clean check on 2014–17, and a book running it beside momentum typically made less than momentum alone ([`docs/SWING_REVIVAL.md`](docs/SWING_REVIVAL.md) §10–12).

| Mode | Status | Product | Data | When it runs | Strategy |
|---|---|---|---|---|---|
| **momentum** | **active: the whole book** | CNC (delivery), paper only | NSE's equity list + Yahoo daily bars (free) | 17:40 IST on weekdays, GitHub Actions | The 15 strongest of every NSE-listed stock by 12-1 momentum, re-ranked every 5 sessions |
| **swing** | **shadow** since 11 Dec 2026: ₹50,000 notional, not in the book | CNC (delivery), paper only while in shadow | NSE's equity list + NSE results announcements and filings + Yahoo daily bars + free news headlines (Yahoo, Google News) | after the close on weekdays, GitHub Actions | E1: a top-30% 12-1 momentum stock whose results beat the market by 4% or more over the results day and the next, bought at the following open; stop 15% under that close, out after 40 sessions; sentiment can lift or block a setup but never sizes it |
| **intraday** | retired 3 Nov 2026 | MIS (5x margin) | Yahoo 5-minute bars (free) | never (flat) | Opening-range breakout with VWAP and volume confirmation, long and short |

Execution is **paper by default**. A Zerodha Kite Connect adapter switches on when API credentials are configured (see [Kite](#zerodha-kite)).

This is V3, a rebuild after V2 stopped trading on 14 Sep 2026. The full story is in:
- [`docs/AUTOPSY_V2.md`](docs/AUTOPSY_V2.md): why V2 froze;
- [`docs/RESEARCH.md`](docs/RESEARCH.md): what the data supports;
- [`docs/DIAGNOSIS.md`](docs/DIAGNOSIS.md): why the first live weeks lost money, and what changed.

The V1/V2 code lives in [`legacy/`](legacy/).

---

## Honest status

All numbers below come from the bot's own code run on real NSE data, net of Zerodha costs.

**Why one strategy.**
- The owner chose growth over hit rate and smooth returns (Nov 2026).
- Momentum is the only design here with an out-of-sample record.
- Intraday had no edge: 55 live trades lost 0.30R each after costs, and no research variant was ever net-positive.
- Swing's full-engine backtest makes +2.9% a year, less than its idle cash would earn in a liquid fund.
- Swing's redesign S5 failed its pre-registered walk-forward test in Dec 2026: −0.18R a trade after costs (t = −2.5), and a loss in 7 of 8 years.
- The swing lab found why: S5 bought bounces that fade, and a ~0.5% round trip beats every short-horizon drift except momentum leaders'.
- Its replacement L1 passed a sealed Jul 2022 – Dec 2026 holdout: 192 trades, +3.08% net a trade, t 2.13.
- L1 netted ₹412 after Jul 2024, and its typical quarter made +1.3% against momentum's +11.1% ([`docs/SWING_REVIVAL.md`](docs/SWING_REVIVAL.md) §6–7).
- Post-results drift, dated by NSE's own records, is the one short-horizon edge that held on unseen data. Held broadly as E1, it made +2.83% a trade on 2022–26 but lost on 2014–17. It replaced L1 in shadow on 12 Dec 2026 (§9–12). Since 28 Dec 2026 the company's announcement dates each result (§14).

**Momentum is the whole book now.**
- **15 names since Dec 2026, 10 before.** Same ranking, same exit below rank 30 (round 19, [`docs/REVIEW_2026-12.md`](docs/REVIEW_2026-12.md) §3).
  - After heavy slippage and tax, 2010–26: 24.3% a year against 21.2% for 10 names, with a worst fall of 57% against 62%.
  - The evidence is post-hoc and the gain comes from 2018 on, so treat it as a moderate bet, not a proven one.
  - The new slots fill as sales free cash, which took about 3 months in the backtests. The backtest figures below are for the 10-name book.
- **Size and filter tested in Nov 2026, nothing changed then.** Round 10 ([`docs/RESEARCH.md`](docs/RESEARCH.md)) re-tested the design for a 3–5 year horizon on ₹1.5L: top 5, 7, 10 or 15, with and without a filter against stocks that just jumped. Its pre-registered rule kept the deployed design, **top 10, 12-1 momentum, every 5 sessions**.
  - Holding 5 or 7 names fell 59–68% at worst.
  - The filter's lead came almost entirely from the years it was found in.
- **What ₹1,50,000 became in the backtest,** every start date since Jul 2018 (310 three-year and 190 five-year windows):

  | After | Worst | 10th percentile | Median | 90th percentile |
  |---|---|---|---|---|
  | 3 years | ₹2.24 L | ₹3.13 L | ₹4.17 L | ₹5.07 L |
  | 5 years | ₹3.07 L | ₹4.46 L | ₹7.88 L | ₹13.0 L |

  **Read that as an upper bound, not a forecast:**
  - stocks delisted before today are missing, which flatters every momentum figure;
  - 2018–26 contained one of the largest smallcap booms on record;
  - the windows overlap, so there are fewer than three independent 3-year periods;
  - short-term capital gains tax isn't charged.
- **Risk.** The worst drawdown on the way was **−53%**.
  - Half of all sessions were spent 20%+ below the previous high.
  - 28% of 12-month windows lost money.
  - 53% of trades made money; the best tenth of trades made all of the profit.
- **Against funds.** Untouched Jul 2018 – Jul 2023: +22.6% to +32.6% CAGR across rebalance timings, against +21.7% for the median active smallcap fund and +28.7% for the best. Jul 2018 – Oct 2026: +30.2% to +37.7%, against +18.5% and +24.5% (rounds 5–8).
- **Engine fidelity.** The live engine, replayed on real data, matches the research within a few tenths of a point on the same rebalance days.
- **Live so far.** From 5 Oct to 20 Nov 2026 it made **−9.6%** (time-weighted, so the money moved in on 3 Nov counts as neither gain nor loss).
  - Over the same sessions, an equal-weight hold of every eligible NSE stock made −1.1%, the Nifty 500 +8.1% and the Nifty 50 +12.4%.
  - 15% of B4's 32-session stretches since 2018 were as bad or worse.
  - The research simulator, replaying B4 from the same first decision, made −8.2%, so the live bot is within 1.4 points of the research (the checkpoint's test below).
  - The BHAGYANGR demerger, first booked as an 89% loss, is credited (see [corporate actions](#sleeves-and-corporate-actions)).
- **Faster or more aggressive? Not without a worse left tail.** Round 11 ([`docs/RESEARCH.md`](docs/RESEARCH.md)) judged six changes on rolling 2-year results: 6-1 momentum, rebalancing every 2 sessions, a tighter hold band, volatility targeting, and two margin designs.
  - 6-1 momentum had a higher median, but 11% of its 2-year windows lost money, against 2% for the deployed design.
  - Volatility targeting cut returns.
  - Margin fell 59–66% at worst, and margin (MTF) doesn't cover the BE-series names the book often holds.
- **What ₹1,50,000 became after 2 years** in the backtest: worst ₹1.36 L, 10th percentile ₹1.70 L, median ₹2.82 L, 90th percentile ₹4.81 L. Same upper-bound caveats as above.

**The 6-month plan.**
- **Six months of returns can't prove it works.** Since 2018, B4 was ahead of the market after 6 months only 55% of the time, and lost money in 34% of 6-month stretches. After 2 years: 74% ahead, 3% losing.
- **So the checkpoint tests what 6 months can show** (`study=checkpoint`, pre-registered; runs on the 1st of every month). On or after **31 May 2027**, real money goes on when:
  - the live return is within 5 points of the research replay;
  - the 55% latch has never tripped, even if it has since lifted itself;
  - no corporate-action flag is older than 10 sessions.
- **Beating the market by then is not a condition.** Making it one would mean buying after luck and quitting after bad luck.
- **The V4 filter is decided there too, on data it has never seen.** It switches on if it leads at 4 of 5 rebalance timings from 3 Nov 2026 by 3+ points. On 20 Nov: 5 of 5, +1.7 points.
- **Real money, in practice.** The momentum book trades 0–3 orders a week, at the open after a rebalance. Placing them by hand from the emailed report needs no Kite Connect subscription or static IP; set up email ([`docs/SCHEDULING.md`](docs/SCHEDULING.md)) first.

**Retired.**
- **Swing (S4b).** S4b dip reversion passed out-of-sample on 2023–26 (+0.69% a trade), then failed on untouched 2018–20 data and froze in the COVID crash. Its successors: S5 failed; L1 runs in shadow (above).
- **Intraday.** Live data collection showed what the research did: costs of 0.19R a trade against a gross edge of about zero.
- **The V2 breakout signal** lost money in both halves of the history and was removed.

The engine history behind swing's design (Kelly sizing collapse, breaker deadlock, the regime dial) is in [`docs/RESEARCH.md`](docs/RESEARCH.md), rounds 1–3.

Run `python -m nsebot backtest` (or the `nsebot research` workflow) for the full-engine portfolio backtest on current data.

---

## How a day works

```
Yahoo (free) ──► DailyMarket / 5m bars ──► signal engine ──► allocator + half-Kelly sizer
                                                                      │
   state/  ◄── ledger (state.json, trades.csv, equity.csv) ◄── broker (paper | kite)
     ▲                                                                │
     └──── committed by the workflow ◄── exits (stop / target / trail / 15:10 square-off)
                                         circuit breakers (loss streak, daily loss, drawdown, kill file)
```

**Swing (E1, shadow), end of day:**
1. Read the last 45 days of NSE results announcements, filings and board meetings into a saved calendar (`nsebot/results_feed.py`). The earliest timestamp dates a result; the report warns if too few have one. If NSE refuses, leave the session to a later scheduled run; the last run before the open processes it with no new entries.
2. Fetch every stock on NSE's list (E1 ranks the whole market), then fill yesterday's plans at today's open. A plan cancels if the open is already through its stop.
3. Rescale any holding whose stock split or issued a bonus. Then walk each position through every bar it hasn't seen yet. Exits:
   - the gap-aware stop;
   - 40 sessions;
   - nothing else: no trail and no target.
   In governor recovery, or on vetoing news about the holding, it gains a profit lock: breakeven once +1R, then a 3× ATR chandelier (2× once +2R).
4. Check the circuit breakers and read the risk governor's directive.
5. Find leaders whose results reaction is known as of today's close, and drop any name the momentum sleeve holds or is buying.
   - Read news sentiment for the rest and for the holdings.
   - Grade each setup C/B/A/A+, or veto it, and keep those at the governor's minimum tier.
   - Size the strongest reactions at 1.5% of sleeve equity at risk, a tenth of the sleeve at most (half the risk in recovery).
6. Persist state, including the results calendar and the point-in-time sentiment log.

A session that has already been processed is skipped, so re-runs are safe. Missed days catch up bar by bar.

**Momentum, end of day (`nsebot/engine/momentum.py`):**
1. Take in cash from any retired sleeve that is now flat (recorded as a flow on both sides).
2. Corporate actions on what is held:
   - rescale for splits Yahoo has adjusted, checked against the last bar and the bar the stock was bought on;
   - apply anything newly recorded in `state/momentum/corporate_actions.json`;
   - flag any holding that opened and closed 30%+ under its previous close.
3. Fill the last rebalance's orders at today's open: sales first, then buys and top-ups in rank order. A stock frozen at its circuit limit all day, or one that didn't trade, gets no fill. A sale that can't fill waits for the next rebalance.
4. Mark the book to today's closes and check the breakers (55% drawdown latch, which lifts itself after 21 sessions; kill switch).
5. Every 5 sessions, rank every NSE-listed stock that is eligible today (₹5 cr median traded value, price ≥ ₹50, a year of history) by 12-1 momentum.
   - Sell holdings that fell out of the top 30 or stopped being eligible. A flagged corporate-action suspect is never sold here.
   - Fill empty slots from the top 30 at a fifteenth of equity each, while cash covers at least half a slot.
   - After money has moved in, also top every holding still in the top 30 up to that fifteenth.
6. Persist state.

The live engine is checked against the research simulator: run session by session on the same history, it produces the same equity every day and the same total costs (`tests/test_momentum.py`).

**Intraday** is retired (see [Sleeves](#sleeves-and-corporate-actions)). Its engine still works as below, and comes back by setting it `active` again:

**Intraday, polled after every 5-minute bar:**
1. Fill pending orders at the next bar's open.
2. Run exits: square-off at **15:10**, then the gap-aware stop, then the trail (breakeven at +1R, then a chandelier trail at 2× ATR, tightening to 1.2× ATR).
3. Check breakers. Hitting the daily loss limit closes everything.
4. Place new opening-range breakout entries (09:30–13:30, at most one trade per stock per day).
5. Persist state after every step.

---

## Risk architecture (`nsebot/risk/`)

| Control | Swing | Intraday | Momentum |
|---|---|---|---|
| Sizing | **Fixed fractional (E1)**: 1.5% of sleeve equity at risk per trade (the hard cap), a tenth of the sleeve at most, scaled only down by the loss-streak breaker and the risk governor; a trade whose round-trip charges exceed 0.15R is skipped. | Half-Kelly on net R, shrunk toward the out-of-sample prior | **Equal weight**: a fifteenth of equity per slot, as tested |
| Risk per trade | 1.5% for E1, as tested (half in governor recovery). Kelly is monitored and reported, but doesn't set the size. | 0.5% floor (measured edge is negative) to 2% cap | No stop: a holding leaves when it drops out of the top 30 or stops being eligible |
| Buying power | Cash × 1 (CNC) | Cash × 5 (MIS margin) | Cash × 1 (CNC); sale proceeds fund the same open's buys |
| Other caps | E1: 10 positions, 15% total open risk, ≤10% of the sleeve in one name, no sector cap (none was tested), ≤1% of the stock's daily traded value, never a name the momentum sleeve holds or is buying. The regime dial doesn't cap its entries (none was tested). | 3 positions, 5% total open risk, 1 per sector | 15 positions; no sector cap (none was tested) |
| Consecutive-loss breaker | 3 losses in a row halve the size until a winner or 5 sessions. Never sizes up. | 3 losses: done for the day. The next session trades at half size until a winner, then reduced size expires anyway. | None |
| Edge monitor | Warns when the bot's own Kelly estimate is negative after 60 or more trades | Same | — |
| Paralysis alert | Warns (and emails) after 3 sessions in a row with signals and free slots but no entry | — | Warns after 2 rebalances in a row that buy nothing despite free slots; skips (and warns about) a rebalance that sees implausibly few eligible stocks, a data fault, rather than selling the book |
| Corporate actions | — | — | A 30%+ gap down at the open and the close freezes the holding (never sold by a rebalance) and warns every run until `corporate_actions.json` records it. Splits are rescaled automatically, including ones Yahoo adjusts late |
| Daily loss limit | 5% | 3%, closes everything | None |
| Drawdown latch | 25% from peak: entries stop until a human deletes `state/<mode>/BREAKER_TRIPPED_<mode>` (committed by the workflow, so it survives fresh checkouts). Deleting it restarts the drawdown from that day's equity. | Same | **55%** from peak; stops buys, never sales. It has been reached in backtests (9 of 15 runs at heavy slippage), so it lifts itself after 21 sessions, with an alert each way. Deleting the file lifts it sooner. Money moved in raises the peak by the same rupees, so a deposit never hides a drawdown |
| Kill switch | Create a file named `STOP_TRADING` | Same | Same |

**Book-level risk governor** (`nsebot/risk/governor.py`, state in `state/governor/`). The momentum run marks the whole real book each evening against fixed levels: ₹1,50,000 start, ₹1,40,000 floor, ₹1,32,000 hard floor.
- **Normal** at or above the floor.
- **Recovery** below it: 3 cycles of 5 sessions to close back above the floor, with swing at half risk, A+ setups only and tighter trails.
- **Killed** if the window runs out or the hard floor is touched: no new swing entries, while every exit keeps working. Momentum keeps trading under its own 55% drawdown latch. A report goes to `state/governor/KILL_REPORT.md` and an alert email is sent. It stays killed until a human deletes `state/governor/GOVERNOR_KILLED`, which re-bases the levels on that day's equity.

Replayed over the live book since October 2026, it would have entered recovery three times, recovered each time within 7 sessions, and never killed. A kill halts swing only (owner's decision, 11 Dec 2026). Letting it halt momentum buys too would have killed a book started in 2018 within three months, ending it at ₹1.34L instead of ₹10.3L ([`docs/SWING_REVIVAL.md`](docs/SWING_REVIVAL.md) §4). `GovernorConfig.kill_halts` can opt momentum back in.

Exits are never blocked by a breaker. Prices are snapped to the instrument's tick size in the conservative direction: the band table as a fallback, Kite's instrument master when available.

---

## Sleeves and corporate actions

**`state/sleeves.json`** says which sleeves trade:
- **`active`**: trades as designed.
- **`shadow`**: runs its engine end to end every session on notional capital in `state/shadow/<mode>/`. It is paper only and outside the book total, and no money moves. It is how a redesigned sleeve earns a forward record before it gets capital.
- **`retired`**: takes no new entries and cancels queued ones, but its open positions still run to their exits. Once it is flat:
  - the schedule gate never runs it again, even from an external trigger;
  - the next momentum run takes its cash (`sweep_to`).

Each bot's return in the README table is time-weighted, so money moved between bots is never counted as profit or loss. To bring a sleeve back:
1. Set it `active`.
2. Give it cash. Nothing moves back automatically.

**`state/momentum/corporate_actions.json`** records what a flagged holding went through. The engine applies each entry once, by its `id`:

```json
[{"id": "BHAGYANGR-2026-10-08-demerger", "type": "demerger", "symbol": "BHAGYANGR", "ex_date": "2026-10-08",
  "new_symbol": "TIERAMET", "ratio": 1, "value_per_share": 415.58}]
```

| `type` | What happens |
|---|---|
| `demerger` | Credits `ratio` new shares for every share held into the ex-date, at `value_per_share`: the parent's last close before the ex-date minus its ex-date open. They are valued at that until the new company lists on Yahoo, then marked to market and ranked like any other stock. A journal row adds the same rupees to the realised P&L. |
| `split` | Multiplies the share count by `ratio` for a split Yahoo never adjusts. |
| `market_move` | Clears the flag: it really was a fall, and the normal rules apply again. |

The file already credits the 12 Tieramet shares from BHAGYANGR's 8 Oct 2026 demerger (₹4,987). If Tieramet lists under a symbol other than `TIERAMET`, change `new_symbol` before it lists.

---

## Run it

```bash
pip install -r requirements.txt

python -m nsebot swing        # end-of-day cycle (after 17:00 IST)
python -m nsebot intraday     # blocks until the 15:10 square-off
python -m nsebot momentum     # momentum sleeve, end of day (paper only)
python -m nsebot status       # cash, open positions, pending orders, P&L per sleeve
python -m nsebot backtest     # full-engine portfolio backtest on real data

python -m pytest tests diagnostics -q
```

Environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `SWING_CAPITAL`, `INTRADAY_CAPITAL`, `MOMENTUM_CAPITAL` | 50000 | Paper starting capital for each sleeve (a shadow sleeve uses the `capital` in `state/sleeves.json`) |
| `NSEBOT_BROKER` | `paper` | `paper` or `kite` (swing and intraday; momentum is paper only; a shadow sleeve refuses `kite`) |
| `NSEBOT_SENTIMENT` | on | `off` makes every swing sentiment reading neutral (no news requests) |
| `EMAIL_SENDER`, `EMAIL_PASSWORD`, `EMAIL_RECIPIENT` | — | Daily report and alert emails (Gmail app password). While any is missing, every run says so at the top of its log and job summary |

**GitHub Actions:**
- `main.yml` runs the swing cycle, `intraday.yml` the intraday session and `momentum.yml` the momentum sleeve. Each commits its own `state/<mode>/` folder (swing in shadow: `state/shadow/swing/`; the momentum run also writes `state/governor/`) and has its own queue.
- Each job checks out the branch as it is when the job starts, not the commit it was queued on, so a run that waited behind another sees the state that one saved.
- An intraday session that would outlive GitHub's 6-hour job limit squares off before it.
- After each run, `scripts/commit_state.sh` saves the bot's state and redraws the chart and table at the top of this README (`scripts/progress.py`, charts in `docs/progress/`). Delete the block between the `progress` markers to switch it off.
- GitHub runs this repo's schedules hours late and sometimes drops one, so each bot is scheduled many times. A seconds-long first step (`scripts/should_run.py`) stops every slot after the first successful one, so the bots run on their own and never lose a session as long as one slot gets through before the next open.
- For on-time runs (needed for intraday) and email reports, see [`docs/SCHEDULING.md`](docs/SCHEDULING.md). Both are one-time, free setups.
- On rebalance days `momentum.yml` downloads NSE's equity list (saved to `state/momentum/` as a fallback for up to 30 days) and about 2,600 symbols from Yahoo, which takes a few minutes. Other days it fetches only the holdings.
- Scheduled workflows only run from the **default branch**, so this code must be merged into `main` to go live.
- `research.yml` runs the tests and the backtest on every push to a branch other than `main`, any study on demand (`study=`), and the 6-month checkpoint study on the 1st of every month.

---

## Zerodha Kite

```bash
pip install -r requirements-kite.txt
export KITE_API_KEY=... KITE_API_SECRET=...
python -m nsebot.kite_login                  # once per trading day: open the URL, log in
python -m nsebot.kite_login <request_token>  # writes .kite_token.json (gitignored)
NSEBOT_BROKER=kite python -m nsebot swing
```

What the adapter (`nsebot/broker/kite.py`) handles:
- **Rate limits.** Per-endpoint token buckets plus caps on orders per minute and per day.
- **Daily token expiry (~06:00 IST).** An expired token raises `TokenExpired`: the bot alerts and halts new entries. Exchange-side GTT / SL-M stops keep open positions protected even after the token dies.
- **Safe retries.** After an ambiguous failure, the adapter searches the order book for the order's tag before retrying, so a timeout can't turn into a duplicate position.
- **Pre-trade margin check.** A shortfall raises an error instead of the exchange silently rejecting the order.
- **Exchange-correct prices.** Tick and lot sizes come from the instrument master.

Requirements and caveats:
- You need a Kite Connect subscription. The free personal account doesn't include the API.
- Under SEBI's retail-algo rules, live order placement requires a **static IP registered with Zerodha**. GitHub Actions runners don't have one, so use a VPS. Check Zerodha's current requirements first.
- The adapter is unit-tested against a fake client only. Do the first live runs at minimum size.

---

## Layout

```
nsebot/
  signals/      earnings.py (swing E1) · leader.py (L1) · pullback.py (S5) · reversion.py (S4b) · momentum.py (12-1 ranking) · intraday.py (ORB) · swing.py (breakout, research only)
  sentiment/    headline sources · lexicon scorer · provider (never raises; cache + point-in-time log)
  risk/         sizing.py · exits.py · breakers.py · allocator.py · governor.py (book-level floor) · conviction.py (tiers)
  engine/       swing.py · momentum.py · intraday.py · book.py · market_view.py
  broker/       paper.py · kite.py · base.py
  research/     event_study.py · experiments.py · attribution.py · hurdle.py · phase5*.py · symbol_check.py · diagnosis.py · growth.py · swing_wf.py · swing_lab*.py · swing_holdout.py · earnings_lab.py · earnings_book.py · book_outlook.py · event_guard.py
  backtest.py   data.py  listing.py  market.py  ledger.py  costs.py  ratelimit.py  regime.py  notify.py  results_feed.py  sleeves.py  book_governor.py
state/          live paper state, committed by the workflows; sleeves.json and momentum/corporate_actions.json are edited by hand
docs/           AUTOPSY_V2.md · RESEARCH.md · DIAGNOSIS.md · SWING_REVIVAL.md · SCHEDULING.md · progress/ (README charts, drawn by the bots)
scripts/        should_run.py (schedule gate) · commit_state.sh · progress.py (README chart and table)
diagnostics/    offline reproduction of the V2 locks
legacy/         V1/V2 code and their trade logs
```

---

## Disclaimer

This trades paper money. It is not investment advice.
- **No strategy guarantees a return, and this one comes with deep drawdowns.** The book now runs a single momentum strategy whose backtested worst drawdown was 53%, and which spent half its sessions 20%+ below its high.
- **Its edge over the market is real but statistically modest,** and every backtest figure above is flattered by the stocks missing from free data.
- **For real capital,** anyone adapting it does so at their own risk, and should start small with a Kite shadow run. Short-term capital gains tax on a weekly rotation would cost roughly 5–6 points a year against a fund held for years.
