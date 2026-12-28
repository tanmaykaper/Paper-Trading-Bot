"""Which NSE record says when a result became public?

    python -m nsebot.research.results_dates --out research_results

A data check, not a strategy test: it measures no returns to a rule and
chooses nothing about E1. E1 dates a result by NSE's quarterly filings list
(earnings_lab.py). From 2025 NSE files results under Integrated Filing
instead, so that list is almost empty and the dates fall back to the board
meeting's.
"""

import argparse
import base64
import collections
import gzip
import logging
import os
import re
import sys
import time

import pandas as pd

from .earnings_lab import NSE_API, _records, _session, parse_meetings

logger = logging.getLogger(__name__)

INTEGRATED = (NSE_API + '/integrated-filing-results?index=equities&type=Integrated%20Filing-%20Financials'
              '&period_ended=all&from_date={a}&to_date={b}&page={page}&size={size}')
OLD = NSE_API + '/corporates-financial-results?index=equities&period=Quarterly&from_date={a}&to_date={b}'
MEETINGS = NSE_API + '/corporate-board-meetings?index=equities&from_date={a}&to_date={b}'
ANNOUNCED = NSE_API + '/corporate-announcements?index=equities&from_date={a}&to_date={b}'

SUBMITTED = re.compile(r'(submitted|informed).{0,60}financial results? .{0,40}(period|quarter|half|nine|year)', re.I)
SEASONS = (('2024-Q1', '2024-07-01', '2024-08-31'), ('2027-Q1', '2026-07-01', '2026-08-31'),
           ('2027-Q2', '2026-10-01', '2026-11-30'))


def ask(s, url):
    """(status, payload or None, bytes, seconds)."""
    t = time.time()
    try:
        r = s.get(url, timeout=60)
        out = (r.status_code, r.json() if r.status_code == 200 else None, len(r.content), round(time.time() - t, 1))
    except Exception as e:
        out = (f'{type(e).__name__}: {str(e)[:120]}', None, 0, round(time.time() - t, 1))
    time.sleep(1.0)
    return out


def _day(x):
    return x.strftime('%d-%m-%Y')


def season(s, start, end):
    """Every record of one results season: (source, symbol, kind, time), as NSE wrote it."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows, notes = [], []
    st, p, n, sec = ask(s, INTEGRATED.format(a=_day(start), b=_day(end), page=1, size=20000))
    notes.append(f"integrated {st} {len(_records(p))} of {p.get('totalCount') if isinstance(p, dict) else None}, {sec}s")
    rows += [('integrated', x.get('symbol'), x.get('type_Sub'), x.get('broadcast_Date') or x.get('revised_Date'),
              x.get('qe_Date')) for x in _records(p)]
    st, p, n, sec = ask(s, OLD.format(a=_day(start), b=_day(end)))
    notes.append(f'old {st} {len(_records(p))}, {sec}s')
    rows += [('old', x.get('symbol'), x.get('period'), x.get('exchdisstime'), x.get('toDate')) for x in _records(p)]
    st, p, n, sec = ask(s, MEETINGS.format(a=_day(start), b=_day(end)))
    notes.append(f'meetings {st} {len(_records(p))}, {sec}s')
    rows += [('meeting', x[0], '', str(x[2].date()), '') for x in parse_meetings(p)]
    for a in pd.date_range(start, end, freq='5D'):
        b = min(a + pd.Timedelta(days=4), end)
        st, p, n, sec = ask(s, ANNOUNCED.format(a=_day(a), b=_day(b)))
        hit = [x for x in _records(p) if SUBMITTED.search(str(x.get('attchmntText')))]
        notes.append(f'announcements {a.date()}: {st} {len(_records(p))}, {len(hit)} hits, {sec}s')
        rows += [('announced', x.get('symbol'), x.get('desc'), x.get('exchdisstime') or x.get('an_dt'), '') for x in hit]
    return pd.DataFrame(rows, columns=['source', 'symbol', 'kind', 'time', 'period']).drop_duplicates(), notes


def wording(s, months=('2017-08', '2018-11', '2020-02', '2021-08', '2022-11', '2024-02', '2025-05', '2025-08', '2026-02', '2026-11')):
    """How companies word a results announcement, by year, and whether a whole month fits one request."""
    out = []
    for m in months:
        a = pd.Timestamp(m + '-01')
        st, p, n, sec = ask(s, ANNOUNCED.format(a=_day(a), b=_day(a + pd.offsets.MonthEnd(0))))
        rec, c = _records(p), collections.Counter()
        for x in rec:
            t = str(x.get('attchmntText'))
            if re.search(r'financial result', t, re.I) or re.search('result', str(x.get('desc')), re.I):
                t = re.sub(r'^.{2,90}?(?= has )', '<co>', t)
                t = re.sub(r'(\w+ \d{1,2},? \d{4}|\d{1,2}[-/. ]\w+[-/. ]\d{4})', '<date>', t)
                c[(x.get('desc'), t[:130])] += 1
        out += [f'WORDS {m}: {st} {len(rec)} records {n:,}B {sec}s'] + [f'WORDS   {k} {d} :: {t}' for (d, t), k in c.most_common(9)]
    return out


def run(out_dir):
    """NSE's calendar from Apr 2017 by the live feed's own fetch, printed for an offline re-run of E1."""
    import concurrent.futures as cf
    from .earnings_lab import CAL_FROM, fetch_calendar
    today = pd.Timestamp.today().normalize()
    p = ask(_session(), ANNOUNCED.format(a='13-08-2018', b='14-08-2018'))[1]
    print('OLD RECORD', [{k: x.get(k) for k in ('an_dt', 'exchdisstime', 'dt', 'sort_date', 'difference')} for x in _records(p)[:3]])
    edges = [CAL_FROM, pd.Timestamp('2018-06-01'), pd.Timestamp('2019-07-01'), pd.Timestamp('2020-09-01')]
    with cf.ThreadPoolExecutor(3) as ex:
        got = list(ex.map(lambda k: fetch_calendar(edges[k], edges[k + 1] - pd.Timedelta(days=1), pause=0.5), range(3)))
    ev = pd.concat([g[0] for g in got], ignore_index=True)
    print('failed', [g[1] for g in got])
    print(ev.groupby([ev['when'].dt.year, 'source']).size().unstack().to_string())
    day = ev['when'].dt.normalize()
    ev = ev.sort_values('when').groupby(['symbol', day, 'source'], sort=False).head(1)      # the first of a day is enough
    ev['when'] = ev['when'].dt.strftime('%y%m%d%H%M')
    ev['source'] = ev['source'].str[0]
    raw = base64.b64encode(gzip.compress(ev.sort_values(['symbol', 'when']).to_csv(index=False).encode(), 9)).decode()
    print('size', len(ev), len(raw))
    for i in range(0, len(raw), 4000):
        print('DATA', raw[i:i + 4000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='research_results')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    run(args.out)


if __name__ == '__main__':
    main()
