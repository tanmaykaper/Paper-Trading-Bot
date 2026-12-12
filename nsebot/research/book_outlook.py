"""Book outlook — what six months of each whole book has looked like, 2014-2026.

    python -m nsebot.research.book_outlook --out research_results

The owner asked what the book would return over the next six months with
momentum and swing running together. Nobody can know one number; the
honest forecast is the spread of what the same book did over every
six-month stretch of history. This study measures that spread for three
whole books, each with designs fixed before the run (nothing is chosen
here):

  A  momentum on the whole book (B4: 12-1 momentum, top 10, band 30,
     every 5 sessions) — what runs today.
  B  momentum on two thirds + the old swing on one third, as it ran until
     3 Nov 2026: S4b dip reversion through the live swing engine, on the
     live list, with its own sizing and 25% drawdown latch, no governor.
  C  momentum on two thirds + the earnings book on one third (round 18's
     selection: leaders top 30%, EAR >= 4%, 10 slots, stop 15%, hold 40,
     no market filter).

Three windows, each with its own panel as in round 18: Jun 2014 - Jun 2017,
Jul 2017 - Jun 2022 and Jul 2022 - Dec 2026. Each book starts each window
fresh; daily returns are then chained into one 2014-2026 series and every
126-session (six-month) stretch is measured. Zerodha CNC charges and 5 bps
slippage a side throughout; momentum's holdings are off-limits to swing.

Stated up front: overlapping stretches are not independent (12 years hold
about 24 separate half-years); today's NSE list misses delisted companies,
which flatters every long book; and C's 2017-2026 part is where its design
was chosen or already seen, so its numbers there are optimistic.
"""

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

from ..config import BotConfig
from ..signals import ReversionSignalEngine
from ..universe import SWING_UNIVERSE
from . import earnings_book as B
from . import earnings_lab as E
from . import swing_holdout as HO
from . import swing_lab as L1
from . import swing_lab3 as L3
from .swing_wf import IndexedMarket, curve_stats, frames_from_panel, lock_fn, swing_run

logger = logging.getLogger(__name__)

PICK = B.PSpec(theta=0.04, leader=0.70, slots=10, stop_pct=0.15, hold=40, filt='F0')
BOOK_NOW = 144_040.0               # the paper book at the close of 11 Dec 2026 (state/momentum/equity.csv on main)
BOOK_LABEL = '₹1,44,040'
SIX_MONTHS = 126
RECENT_FROM = pd.Timestamp('2024-07-01')
BOOKS = {'A': 'momentum, whole book (today)', 'B': 'momentum ⅔ + old swing (S4b) ⅓, as before 3 Nov',
         'C': 'momentum ⅔ + earnings book ⅓'}


def old_swing(F, index_df, a, b, held):
    """S4b through the live swing engine on the live list, ₹50k, as deployed."""
    cfg = BotConfig()
    frames = frames_from_panel(F.Q, F.P, [s for s in SWING_UNIVERSE if s in set(F.symbols)])
    hi = F.dates[b]
    idx = index_df[pd.to_datetime(index_df['datetime']) <= hi]
    mkt = IndexedMarket(frames, idx, ReversionSignalEngine(cfg.reversion))
    sess = [d for d in mkt.dates if F.dates[a] <= d <= hi]
    eq, trades, info = swing_run(mkt, cfg, L3.SLEEVE, sess, L3.SLIP_BPS, locks=lock_fn(held, F.P))
    return eq, trades, info, len(frames)


def books(F, index_df, ev, isins, a, b, label):
    """The three books on one window -> dict of equity curves and notes."""
    dates = F.dates[a:b + 1]
    w = B.window(F, ev, isins, [PICK], a, b, L1.HALF, label)
    mom15, _ = L1.momentum_book(F, L3.BOOK, a)
    mom10, held = L1.momentum_book(F, L3.MOM_CAPITAL, a)
    s4b, t4b, info, n_u1 = old_swing(F, index_df, a, b, held)
    s4b = s4b.reindex(dates).ffill().fillna(L3.SLEEVE) if len(s4b) else pd.Series(L3.SLEEVE, index=dates)
    out = {'label': label, 'd0': dates[0], 'd1': dates[-1], 'A': mom15.reindex(dates).ffill(),
           'B': mom10.reindex(dates).ffill() + s4b, 's4b': s4b, 's4b_trades': t4b, 's4b_latched': info['latched'],
           'n_u1': n_u1, 'share': w['share']}
    if w['runs']:
        r = w['runs'][0]
        book = r['curve'].reindex(dates).ffill().fillna(L3.SLEEVE)
        out.update(C=mom10.reindex(dates).ffill() + book, book=book, book_trades=r['trades'])
    return out


def chain(parts, key):
    """Daily returns of `key` across windows, chained into one series."""
    rs = [p[key].pct_change().dropna() for p in parts if key in p]
    if not rs:
        return pd.Series(dtype=float)
    r = pd.concat(rs)
    return (1 + r[~r.index.duplicated()]).cumprod()


def spread(eq, k=SIX_MONTHS, since=None):
    v = eq.dropna()
    if since is not None:
        v = v[v.index >= since]
    x = v.to_numpy()
    if len(x) <= k:
        return None
    r = x[k:] / x[:-k] - 1
    q = np.percentile(r, [10, 25, 50, 75, 90])
    return {'n': len(r), 'p10': q[0], 'p25': q[1], 'med': q[2], 'p75': q[3], 'p90': q[4], 'loss': float((r < 0).mean()),
            'worst': float(r.min()), 'best': float(r.max()), 'from': v.index[0], 'to': v.index[-1]}


def run(out_dir, fetch=None, get_list=None, calendar=None, isins=None, probe=None, prior=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or L1.gentle_fetch
    os.makedirs(out_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    if calendar is None:
        got = B.calendar_now(today, probe, prior)
        ev, failed, cal_note = got if got is not None else (pd.DataFrame(columns=['symbol', 'isin', 'when', 'source']),
                                                            [], 'none: NSE refused and no saved calendar')
    else:
        (ev, failed), cal_note = calendar(), 'supplied'
    end = (today + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: E.current_list(out_dir)))()
    listed = list(dict.fromkeys(list(listed) + list(SWING_UNIVERSE)))
    isins = E.isin_map() if isins is None else isins
    logger.info(f'calendar: {cal_note}; fetching {len(listed)} symbols from {B.EARLY_FETCH}')
    raw = L1.patient(fetch, listed, B.EARLY_FETCH, end)
    index_df = L1.patient(fetch, [INDEX_SYMBOL], B.EARLY_FETCH, end)[INDEX_SYMBOL]
    price_cov = sum(1 for s in listed if s in raw) / max(len(listed), 1)
    head = {'note': note, 'price_cov': price_cov, 'n_listed': len(listed), 'cal_note': cal_note, 'failed': failed}
    if price_cov < L3.MIN_COVERAGE:
        md = (f'# Book outlook — VOID\n\nOnly {price_cov:.1%} of {len(listed)} symbols returned prices '
              f'(needs {L3.MIN_COVERAGE:.0%}). Nothing was measured; the run may be repeated.\n')
        _save(out_dir, md)
        return md

    def since(day):
        day = pd.Timestamp(day)
        return ({k: d[pd.to_datetime(d['datetime']) >= day].reset_index(drop=True) for k, d in raw.items()},
                index_df[pd.to_datetime(index_df['datetime']) >= day].reset_index(drop=True))

    parts = []
    logger.info('window 2014-17')
    G = B.build_upto(*since(B.EARLY_FETCH), B.EARLY_END, B.EARLY_FROM)
    parts.append(books(G, index_df, ev, isins, G.start, G.end, 'early'))
    del G
    logger.info('window 2017-22')
    F = L1.build(*since(B.FETCH_START))
    parts.append(books(F, index_df, ev, isins, F.start, F.end, 'mid'))
    del F
    logger.info('window 2022-26')
    H = HO.build(*since(HO.FETCH_FROM))
    i, j = HO.window(H)
    parts.append(books(H, index_df, ev, isins, i, j, 'late'))
    del H
    md = report(head, parts)
    _save(out_dir, md)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def _r(x):
    return '—' if not L3._ok(x) else f'{x * BOOK_NOW:+,.0f}'


def report(head, parts):
    md = ['# Book outlook — six months of each whole book, 2014-2026', '',
          f"Designs fixed before the run (module docstring). List: {head['note']}; {head['price_cov']:.1%} of "
          f"{head['n_listed']} symbols returned prices. Results calendar: {head['cal_note']}; "
          f"{len(head['failed'])} month-requests failed. Rupees are on today's book, {BOOK_LABEL}.", '']
    curves = {k: chain(parts, k) for k in BOOKS}
    md += ['## Every six-month stretch', '',
           '| book | stretches | from | worst 10% | 25% | median | 75% | best 10% | lost money | worst | best |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    rupees = []
    for k, name in BOOKS.items():
        s = spread(curves[k])
        if s is None:
            md.append(f'| {k} · {name} | — | | | | | | | | | |')
            continue
        md.append(f"| {k} · {name} | {s['n']:,} | {s['from'].date()} | {L3._p(s['p10'])} | {L3._p(s['p25'])} | "
                  f"{L3._p(s['med'])} | {L3._p(s['p75'])} | {L3._p(s['p90'])} | {L3._w(s['loss'])} | "
                  f"{L3._p(s['worst'])} | {L3._p(s['best'])} |")
        rupees.append(f"| {k} · {name} | {_r(s['p10'])} | {_r(s['p25'])} | {_r(s['med'])} | {_r(s['p75'])} | "
                      f"{_r(s['p90'])} |")
    md += ['', f'**In rupees on {BOOK_LABEL}, six months on (gain or loss):**', '',
           '| book | worst 10% | 25% | median | 75% | best 10% |', '|---|---|---|---|---|---|'] + rupees
    md += ['', '## By window', '', '| window | book | 6m median | 6m worst 10% | lost money | CAGR | max DD |',
           '|---|---|---|---|---|---|---|']
    for p in parts:
        for k in BOOKS:
            if k not in p:
                md.append(f"| {p['d0'].date()} – {p['d1'].date()} | {k} | VOID (results not dated) | | | | |")
                continue
            s, cs = spread(p[k]), curve_stats(p[k])
            md.append(f"| {p['d0'].date()} – {p['d1'].date()} | {k} | {L3._p(s['med']) if s else '—'} | "
                      f"{L3._p(s['p10']) if s else '—'} | {L3._w(s['loss']) if s else '—'} | {L3._p(cs['cagr'])} | "
                      f"{L3._p(cs['maxdd'])} |")
    md += ['', '## Since Jul 2024 (the latest regime)', '', '| book | stretches | worst 10% | median | best 10% | '
           'lost money | median ₹ |', '|---|---|---|---|---|---|---|']
    for k, name in BOOKS.items():
        s = spread(curves[k], since=RECENT_FROM)
        if s:
            md.append(f"| {k} · {name} | {s['n']} | {L3._p(s['p10'])} | {L3._p(s['med'])} | {L3._p(s['p90'])} | "
                      f"{L3._w(s['loss'])} | {_r(s['med'])} |")
    md += ['', '## The swing sleeves on their own (₹50k each window)', '',
           '| window | sleeve | trades | win | net ₹ | CAGR | max DD | note |', '|---|---|---|---|---|---|---|---|']
    for p in parts:
        t = p['s4b_trades']
        cs = curve_stats(p['s4b'])
        win = L3._w((t['net_pnl'] > 0).mean()) if len(t) else '—'
        net = f"{t['net_pnl'].sum():+,.0f}" if len(t) else '+0'
        md.append(f"| {p['d0'].date()} – {p['d1'].date()} | old swing (S4b), {p['n_u1']} names | {len(t)} | {win} | "
                  f"{net} | {L3._p(cs['cagr'])} | {L3._p(cs['maxdd'])} | "
                  f"{'25% latch hit: no new trades after it' if p['s4b_latched'] else ''} |")
        if 'book' in p:
            t, cs = p['book_trades'], curve_stats(p['book'])
            win = L3._w((t['net_pnl'] > 0).mean()) if len(t) else '—'
            net = f"{t['net_pnl'].sum():+,.0f}" if len(t) else '+0'
            md.append(f"| {p['d0'].date()} – {p['d1'].date()} | earnings book | {len(t)} | {win} | {net} | "
                      f"{L3._p(cs['cagr'])} | {L3._p(cs['maxdd'])} | |")
    md += ['', '_Overlapping stretches share most of their days: 12 years hold about 24 separate half-years. '
           'The earnings book was chosen on 2017-22 and 2022-26 was already seen, so C is optimistic there._']
    return '\n'.join(md)


def _save(out_dir, md):
    with open(os.path.join(out_dir, 'BOOK_OUTLOOK.md'), 'w') as fh:
        fh.write(md + '\n')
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
