"""Earnings book — harvesting the post-results drift with breadth instead of tight stops.

    python -m nsebot.research.earnings_book --out research_results

PRE-REGISTERED. Written and committed before this run.

THE PROBLEM. The drift is real: leaders whose results drew a +8% reaction
beat the market by 6.85% over 40 sessions in 2017-22 (t 3.81) and by 2.76%
in 2022-26 (t 2.57, earnings_confirm). But traded as five large positions
with L1's stop (2.5 x ATR, at most 10% away), it made +7.67% a trade on 69
trades in 2017-22 and +0.99% a trade in 2022-26. The days after results are
noisy: in 2022-26 the stop closed 54% of trades at -11.3% on average, and
the 46% that reached the 40-session exit made +15.4%. A small average edge
on a noisy stock is not caught by betting big on a few names; funds that
trade this effect hold many names at once, each small, through the noise.

THE CHANGE. The same signal, held as a broad book inside the owner's risk
cap: each position sized to lose at most 1.5% of the sleeve at its stop
(the owner's maximum), and at most 1/slots of the sleeve, with the stop
far enough away that results-week noise rarely reaches it:
  B10  10 slots, stop 15% under day 1's close (1.5% risk at 10% weight)
  B15  15 slots, stop 20% under day 1's close (1.33% risk at 6.7% weight)
Same entry as earnings_lab: dated by NSE, EAR over day 0 and day 1, bought
at the day-2 open. Same costs (Zerodha CNC, 5 bps a side), the 0.15R cost
gate, momentum's names excluded, locked bars do not fill.

GRID (16): signal {leaders top 30% with EAR >= 8%; leaders top 30% with
EAR >= 4%} x book {B10, B15} x hold {40, 60 sessions} x market filter {F1,
none}. Reference, not selectable: earnings_lab's 69-trade design (5 slots,
L1's stop, 1% risk, hold 40, F1), re-run as a reproducibility check.

SELECTION on Jul 2017 - Jun 2022 only, rounds 1-5's rule: R1 >= 100 trades,
>= 30 each half (split 1 Jan 2020); R2 mean net a trade > 0, t >= 2; R3
both halves positive; R4 > 0 at 15 bps; R5 drawdown shallower than 25%.
Survivors ranked by median rolling 63-session return; the leader must stay
positive in >= 75% of its neighbours (EAR threshold +-2 points; leader cut
top 20% / 40%; hold +-10 sessions; slots +-3 with the same stop; stop +-4
points with the same slots). One design or none.

CONFIRMATION on a window no study in this repository has looked at: Jul
2012 - Jun 2017 (prices from Jan 2011, results dated from Oct 2011), gate
H1-H5 = R1-R5 split 1 Jan 2015. The selected design is CONFIRMED only if it
passes there. VOID for that window if NSE's calendar covers fewer than half
of its eligible names in an average year, or prices cover under 90% of the
list; then nothing is confirmed. Caveat stated now: today's NSE list misses
companies delisted since 2012, which flatters every long strategy, more so
the further back the window.

CALENDAR (added after the first two runs, rules unchanged): NSE refused
both runners, so results from Apr 2017 on are dated from the calendar the
earnings lab fetched (its run's saved artifact), and NSE is asked only for
Oct 2011 - Mar 2017. If NSE still refuses, the early window is VOID.

REPORTED, NOT A TEST: the selected design and the reference on Jul 2022 -
Dec 2026, a window already seen (L1, VCP, and the earnings effect itself);
each window's short-run comparison against the ₹1.5L momentum book,
including the median 6-month (126-session) return in rupees.
"""

import argparse
import dataclasses
import logging
import os
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import earnings_lab as E
from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3
from .diagnosis import adjusted, ca_events
from .experiments import Panel
from .phase5 import FETCH_START
from .phase5b import ever_eligible
from .swing_wf import curve_stats

logger = logging.getLogger(__name__)

EARLY_FETCH, CAL_FROM = '2011-01-01', pd.Timestamp('2011-10-01')
EARLY_FROM, EARLY_END, EARLY_HALF = pd.Timestamp('2012-07-01'), pd.Timestamp('2017-06-30'), pd.Timestamp('2015-01-01')
BOOK_RISK = 0.015
BOOK_INR = 147_000.0
PROBE_URL = E.NSE_API + '/corporate-board-meetings?index=equities&from_date=01-08-2018&to_date=31-08-2018'
PROBE_TRIES, PROBE_WAIT_S = 3, 60
GIVE_UP = 24                    # refusals in a row that end a calendar pass (a year of both endpoints)
PRIOR_RUN = 48844233968         # the earnings lab's run; its artifact holds NSE's calendar from Apr 2017
PRIOR_CALENDAR = 'prior_results/results_calendar.csv'
PRIOR_FROM = E.CAL_FROM         # 2017-04-01


@dataclass(frozen=True)
class PSpec:
    theta: float = 0.08
    leader: float = 0.70
    slots: int = 10
    stop_pct: float = 0.15          # None: L1's stop (2.5 x ATR, 2.5%-10%)
    hold: int = 40
    filt: str = 'F1'
    risk: float = BOOK_RISK

    @property
    def cap(self):
        return L3.CAP_PCT if self.stop_pct is None else 1.0 / self.slots

    @property
    def label(self):
        book = (f'{self.slots} slots, L1 stop, {self.risk * 100:g}% risk' if self.stop_pct is None
                else f'{self.slots} slots, stop {self.stop_pct * 100:g}%')
        return (f'leaders top {round((1 - self.leader) * 100)}% EAR ≥ {self.theta * 100:g}% · {book} · '
                f'hold {self.hold} · {self.filt}')


REFERENCE = PSpec(theta=0.08, leader=0.70, slots=5, stop_pct=None, hold=40, filt='F1', risk=0.010)


def grid():
    return [PSpec(th, 0.70, n, sp, h, f) for th in (0.08, 0.04) for n, sp in ((10, 0.15), (15, 0.20))
            for h in (40, 60) for f in ('F1', 'F0')]


def neighbours(s):
    rp = dataclasses.replace
    return [(f'EAR ≥ {(s.theta - 0.02) * 100:g}%', rp(s, theta=s.theta - 0.02)),
            (f'EAR ≥ {(s.theta + 0.02) * 100:g}%', rp(s, theta=s.theta + 0.02)),
            ('leaders top 20%', rp(s, leader=0.80)), ('leaders top 40%', rp(s, leader=0.60)),
            (f'hold {s.hold - 10}', rp(s, hold=s.hold - 10)), (f'hold {s.hold + 10}', rp(s, hold=s.hold + 10)),
            (f'{s.slots - 3} slots', rp(s, slots=s.slots - 3)), (f'{s.slots + 3} slots', rp(s, slots=s.slots + 3)),
            (f'stop {(s.stop_pct - 0.04) * 100:g}%', rp(s, stop_pct=round(s.stop_pct - 0.04, 4))),
            (f'stop {(s.stop_pct + 0.04) * 100:g}%', rp(s, stop_pct=round(s.stop_pct + 0.04, 4)))]


def signals(F, et, s):
    sig, stop, order = E.signals(F, et, E.ESpec(theta=s.theta, leader=s.leader, hold=s.hold))
    if s.stop_pct is not None:
        stop = F.c * (1 - s.stop_pct)
    return sig & np.isfinite(stop), stop, order


def evaluate(F, et, s, start, end, split, exclude, stress=True):
    sig, stop, order = signals(F, et, s)
    X = SimpleNamespace(F=F, ema={}, sma={5: None})
    ex = L3.Exit3(f'HOLD{s.hold}', 'HOLD', max_hold=s.hold)
    gate = F.gate if s.filt == 'F1' else None
    kw = dict(gate=gate, exclude=exclude, risk=s.risk, slots=s.slots, cap=s.cap)
    curve, trades = L3.simulate(X, sig, stop, order, ex, start, end, **kw)
    st = L3.simulate(X, sig, stop, order, ex, start, end, slip_bps=L3.STRESS_BPS, **kw)[1] if stress else None
    return curve, trades, L3.measure(F, curve, trades, st, split)


def build_upto(raw, index_df, hi, lo_sim):
    """A Lab from frames cut at `hi`, simulating from the first session on or
    after `lo_sim` with enough ranked names (as L1.build does for discovery)."""
    cut = {s: d[pd.to_datetime(d['datetime']) <= hi] for s, d in raw.items()}
    index_df = index_df[pd.to_datetime(index_df['datetime']) <= hi]
    idx_dates = pd.DatetimeIndex(pd.to_datetime(index_df['datetime']))
    broad = {s: d for s, d in cut.items() if len(d) and ever_eligible(d)}
    on_index = {s: d[pd.to_datetime(d['datetime']).isin(idx_dates)].reset_index(drop=True) for s, d in broad.items()}
    P = Panel({s: d for s, d in on_index.items() if len(d) >= 60})
    F = L1.Lab(P, adjusted(P, ca_events(P)))
    n_scored = (F.elig & np.isfinite(F.mom)).sum(axis=1)
    ok = (F.dates >= lo_sim) & (n_scored >= L1.MIN_SCORED)
    F.start = int(np.argmax(ok)) if ok.any() else len(F.dates) - 1
    return F


def years(curves, trades, first, last, end):
    out = []
    for y in range(first, last + 1):
        a, b = pd.Timestamp(f'{y}-07-01'), pd.Timestamp(f'{y + 1}-07-01')
        if a > end:
            break
        row = {'label': f'{y}-{str(y + 1)[2:]}' + (' (to date)' if (b - end).days > 7 else '')}
        for k, eq in curves.items():
            e = eq[(eq.index >= a) & (eq.index < b)].dropna()
            prev = eq[eq.index < a].dropna()
            base = prev.iloc[-1] if len(prev) else (e.iloc[0] if len(e) else np.nan)
            row[k] = float(e.iloc[-1] / base - 1) if len(e) and base else np.nan
        x = pd.to_datetime(trades['exit_time']) if len(trades) else pd.Series(dtype='datetime64[ns]')
        sub = trades[(x >= a) & (x < b)] if len(trades) else trades
        row['n'], row['net'] = len(sub), float(sub['net_pnl'].sum()) if len(sub) else 0.0
        out.append(row)
    return out


def window(F, ev, isins, specs, a, b, split, raw_label):
    """Run `specs` on [a, b] of panel F: rows, curves, momentum and coverage."""
    es = E.event_sessions(F, ev, isins)
    es = es[(es['t0'] + 1 <= b)]
    et = E.ear_table(F, es)
    cov = E.coverage(F, es, a, b)
    share = float(np.nanmean([r['share'] for r in cov])) if cov else 0.0
    out = {'label': raw_label, 'd0': F.dates[a], 'd1': F.dates[b], 'n_sym': len(F.symbols), 'cov': cov,
           'share': share, 'runs': []}
    if share < E.MIN_EVENT_COVERAGE:
        return out
    mom15, _ = L1.momentum_book(F, L3.BOOK, a)
    mom10, held = L1.momentum_book(F, L3.MOM_CAPITAL, a)
    excl = L3.exclusion(held)
    for s in specs:
        curve, trades, m = evaluate(F, et, s, a, b, split, excl)
        m['failed'] = L3.rules(m)
        out['runs'].append({'s': s, 'curve': curve, 'trades': trades, 'm': m})
    out.update(mom15=mom15, mom10=mom10)
    return out


def nse_answers(get=None, tries=PROBE_TRIES, wait=PROBE_WAIT_S):
    """Does NSE's API answer this machine? Some runners are refused outright
    (403 on every request); asking 366 month-requests of one burns the
    job's two hours for nothing."""
    s = None if get else E._session()
    get = get or (lambda url: E._get_json(s, url))
    for i in range(tries):
        if get(PROBE_URL) is not None:
            return True
        if i < tries - 1:
            logger.info(f'  NSE refused the probe; asking again in {wait}s')
            time.sleep(wait)
    return False


def load_prior(path=None):
    """NSE's calendar as the earnings lab fetched it (Apr 2017 on), or None."""
    path = path or PRIOR_CALENDAR
    try:
        df = pd.read_csv(path, dtype={'symbol': str, 'isin': str, 'source': str}, keep_default_na=False)
        df['when'] = pd.to_datetime(df['when'])
        return df[['symbol', 'isin', 'when', 'source']]
    except (OSError, KeyError, ValueError) as e:
        logger.info(f'  no saved calendar at {path}: {type(e).__name__}')
        return None


def calendar_now(today, probe=None, prior=None):
    """(events, failed month-requests, a sentence on where they came from),
    or None when there is no calendar at all. The saved calendar covers Apr
    2017 on; NSE is asked only for what it lacks, and only if it answers."""
    prior = load_prior() if prior is None else prior
    answers = (probe or nse_answers)()
    if prior is None:
        if not answers:
            return None
        ev, failed = E.fetch_calendar(CAL_FROM, today, give_up=GIVE_UP)
        return ev, failed, f'fetched from NSE now, {CAL_FROM.date()} on'
    lo = pd.Timestamp(prior['when'].min()).date()
    src = f'{len(prior):,} records from {lo} saved by the earnings lab (run {PRIOR_RUN})'
    if not answers:
        return prior, [], src + f'; NSE refused this runner, so nothing before {PRIOR_FROM.date()} is dated'
    early, failed = E.fetch_calendar(CAL_FROM, PRIOR_FROM - pd.Timedelta(days=1), give_up=GIVE_UP)
    ev = pd.concat([early, prior], ignore_index=True).drop_duplicates()
    return ev, failed, src + f'; {len(early):,} from {CAL_FROM.date()} to {PRIOR_FROM.date()} fetched from NSE now'


def run(out_dir, fetch=None, get_list=None, calendar=None, isins=None, probe=None, prior=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    if calendar is None:
        got = calendar_now(today, probe, prior)
        if got is None:
            md = ('# Earnings book — VOID\n\nNSE refused every request from this runner and no saved calendar was '
                  'found, so no result could be dated. Nothing was measured; the run may be repeated.\n')
            _save(out_dir, md, [])
            return md
        ev, failed, cal_note = got
    else:
        (ev, failed), cal_note = calendar(), 'supplied'
    end = (today + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: E.current_list(out_dir)))()
    listed = list(dict.fromkeys(listed))
    logger.info(f'results calendar: {cal_note}')
    isins = E.isin_map() if isins is None else isins
    logger.info(f'  {len(ev)} records; {len(failed)} month-requests failed; fetching {len(listed)} symbols')
    raw = L1.patient(fetch, listed, EARLY_FETCH, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], EARLY_FETCH, end)[INDEX_SYMBOL]
    price_cov = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    head = {'note': note, 'price_cov': price_cov, 'n_listed': len(listed), 'n_cal': len(ev), 'failed': failed,
            'cal_note': cal_note}
    if price_cov < L3.MIN_COVERAGE:
        md = (f'# Earnings book — VOID\n\nOnly {price_cov:.1%} of {len(listed)} listed symbols returned prices '
              f'(needs {L3.MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md, [])
        return md

    def since(day):
        day = pd.Timestamp(day)
        return ({k: d[pd.to_datetime(d['datetime']) >= day].reset_index(drop=True) for k, d in raw.items()},
                index_df[pd.to_datetime(index_df['datetime']) >= day].reset_index(drop=True))

    # ── selection: discovery only, the same panel as earnings_lab ──────────
    F = L1.build(*since(FETCH_START))
    assert F.dates[-1] <= L1.DISCOVERY_END, 'holdout data leaked into discovery'
    a, b = F.start, F.end
    disc = window(F, ev, isins, [REFERENCE] + grid(), a, b, L1.HALF, 'discovery')
    pick, tried, survivors = None, [], []
    if disc['runs']:
        rows = disc['runs'][1:]
        survivors = sorted([x for x in rows if not x['m']['failed']], key=lambda x: -L3._z(x['m']['r63_med']))
        es = E.event_sessions(F, ev, isins)
        et = E.ear_table(F, es[es['t0'] + 1 <= b])
        excl = L3.exclusion(L1.momentum_book(F, L3.MOM_CAPITAL, a)[1])
        for x in survivors[:3]:
            nb = [(name, evaluate(F, et, sp, a, b, L1.HALF, excl, stress=False)[2]) for name, sp in neighbours(x['s'])]
            share = float(np.mean([L3._ok(m['mean']) and m['mean'] > 0 for _, m in nb]))
            tried.append((x, nb, share))
            if share >= L3.PLATEAU:
                pick = x
                break
    disc.update(survivors=survivors, tried=tried, pick=pick)
    del F

    # ── confirmation: the untouched early window ───────────────────────────
    specs = [REFERENCE] + ([pick['s']] if pick else [])
    G = build_upto(*since(EARLY_FETCH), EARLY_END, EARLY_FROM)
    early = window(G, ev, isins, specs, G.start, G.end, EARLY_HALF, 'early')
    del G

    # ── already seen: Jul 2022 onward ───────────────────────────────────────
    H = HO.build(*since(HO.FETCH_FROM))
    i, j = HO.window(H)
    late = window(H, ev, isins, specs, i, j, L3.MID, 'late')
    del H

    md = report(head, disc, early, late)
    _save(out_dir, md, [w for w in (early, late)])
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def _money(eq, k=126):
    r = L1.rolling(eq, k)
    return r['med'], r['p10']


def window_section(w, title, split, first_year, focus=None, verdict=False):
    """Rows for every run in window `w`; curves, exits and years for the reference and `focus`."""
    md = [title, '', f"{w['d0'].date()} to {w['d1'].date()}, {w['n_sym']} names.", ''] + E._cov_table(w['cov'])
    md += ['', f"Mean yearly share {w['share']:.0%} (needs {E.MIN_EVENT_COVERAGE:.0%})."]
    if not w['runs']:
        return md + ['', '**VOID: too few dated results in this window. Nothing was measured here.**', '']
    md += ['', L3.HEAD, '|' + '---|' * 19]
    for r in w['runs']:
        tail = ', '.join(r['m']['failed']) or 'passes'
        if verdict and focus is not None and r['s'] == focus:
            tail = '**PASS**' if not r['m']['failed'] else f'**FAIL**: {tail}'
        name = ('reference — ' if r['s'] == REFERENCE else '') + r['s'].label
        md.append(L3._row(name, r['m'], tail))
    md += ['', f'Halves split {split.date()}.', '',
           '| curve (₹50k sleeve; momentum ₹1.5L) | CAGR | max DD | Sharpe | 3m median | 3m p10 | 6m median | '
           f'6m p10 | 6m median on ₹{BOOK_INR / 1e5:.2f}L |', '|---|---|---|---|---|---|---|---|---|']
    pick = [r for r in w['runs'] if focus is not None and r['s'] == focus]
    ref = [r for r in w['runs'] if r['s'] == REFERENCE]
    curves = {}
    if pick:
        curves['selected'] = pick[0]['curve']
    if ref:
        curves['reference'] = ref[0]['curve']
    curves['momentum ₹1.5L'] = w['mom15']
    for k, eq in curves.items():
        cs, x63 = curve_stats(eq), L1.rolling(eq, 63)
        med, p10 = _money(eq)
        rupees = f'{med * BOOK_INR:+,.0f}' if L3._ok(med) else '—'
        md.append(f"| {k} | {L3._p(cs['cagr'])} | {L3._p(cs['maxdd'])} | {L3._f(cs['sharpe'])} | {L3._p(x63['med'])} | "
                  f"{L3._p(x63['p10'])} | {L3._p(med)} | {L3._p(p10)} | {rupees} |")
    for who, rr in (('selected', pick), ('reference', ref)):
        if not rr or not len(rr[0]['trades']):
            continue
        t = rr[0]['trades']
        md += ['', f'Exits, {who}:', '', '| exit | trades | win | net ₹ | net / trade |', '|---|---|---|---|---|']
        for why, x in sorted(t.groupby('exit_reason'), key=lambda kv: -len(kv[1])):
            md.append(f"| {why} | {len(x)} | {L3._w((x['net_pnl'] > 0).mean())} | {x['net_pnl'].sum():+,.0f} | "
                      f"{L3._pp(x['net_ret'].mean())} |")
    main = (pick or ref)[0]
    md += ['', f"| year (Jul-Jun) | {'selected' if pick else 'reference'} | momentum ₹1.5L | trades | net ₹ |",
           '|---|---|---|---|---|']
    ys = years({'s': main['curve'], 'm': w['mom15']}, main['trades'], first_year, w['d1'].year, w['d1'])
    md += [f"| {y['label']} | {L3._p(y['s'])} | {L3._p(y['m'])} | {L3._n(y['n'])} | {y['net']:+,.0f} |" for y in ys]
    return md + ['']


def report(head, disc, early, late):
    md = ['# Earnings book — the post-results drift held as a broad book', '',
          f"Pre-registered (module docstring, committed before this run). List: {head['note']}; "
          f"{head['price_cov']:.1%} of {head['n_listed']} symbols returned prices. Results calendar: "
          f"{head['n_cal']:,} NSE records ({head.get('cal_note', '')}); {len(head['failed'])} month-requests "
          'failed.', '']
    pick = disc['pick']['s'] if disc.get('pick') else None
    md += window_section(disc, '## A · Selection window, Jul 2017 – Jun 2022', L1.HALF, 2017, focus=pick)
    md += ['## B · Selection', '']
    if not disc['runs']:
        md += ['**Nothing could be selected: the calendar was too thin in the selection window.**', '']
    elif not disc['survivors']:
        md += ['**No configuration passed R1-R5.** Nothing is confirmed.', '']
    else:
        md += [f"{len(disc['survivors'])} of {len(disc['runs']) - 1} passed R1-R5: "
               + ', '.join(x['s'].label for x in disc['survivors']) + '.', '']
        for x, nb, share in disc['tried']:
            md += [f"**{x['s'].label}**: neighbours positive {share:.0%} (needs {L3.PLATEAU:.0%})", '',
                   '| neighbour | trades | net / trade | t | net ₹ | half 1 ₹ | half 2 ₹ | max DD |',
                   '|---|---|---|---|---|---|---|---|']
            md += [f"| {name} | {L3._n(m['n'])} | {L3._pp(m['mean'])} | {L3._f(m['t'])} | {m['net']:+,.0f} | "
                   f"{m['d1']:+,.0f} | {m['d2']:+,.0f} | {L3._p(m['c_maxdd'])} |" for name, m in nb]
            md.append('')
        md += [f"**Selected: {disc['pick']['s'].label}.**" if disc['pick'] else
               '**No survivor held across its neighbours.**', '']
    md += window_section(early, '## C · Confirmation on the untouched window, Jul 2012 – Jun 2017', EARLY_HALF, 2012,
                         focus=pick, verdict=True)
    if pick is not None:
        ok = any(r['s'] == pick and not r['m']['failed'] for r in early['runs'])
        md += ['**Confirmed: no — the window is VOID.**' if not early['runs'] else
               f"**Confirmed: {'yes' if ok else 'no'}.**", '']
    md += window_section(late, '## D · Jul 2022 – Dec 2026 (already seen; reported, not a test)', L3.MID, 2022,
                         focus=pick)
    return '\n'.join(md)


def _save(out_dir, md, windows):
    with open(os.path.join(out_dir, 'EARNINGS_BOOK.md'), 'w') as fh:
        fh.write(md + '\n')
    for w in windows:
        for r in w.get('runs', []):
            if r['s'] != REFERENCE:
                try:
                    r['trades'].to_csv(os.path.join(out_dir, f"earnings_book_{w['label']}_trades.csv"), index=False)
                except OSError as e:
                    logger.warning(f'csv not written: {e}')
    step = os.environ.get('GITHUB_STEP_SUMMARY')
    if step:
        with open(step, 'a') as fh:
            fh.write(md + '\n')
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='research_results')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    run(args.out)


if __name__ == '__main__':
    main()
