"""Which NSE record says when a result became public?

    python -m nsebot.research.results_dates --out research_results

A data check, not a strategy test: it measures no returns to a rule and
chooses nothing about E1. E1 dates a result by NSE's quarterly filings list
(earnings_lab.py). From 2025 NSE files results under Integrated Filing
instead, so that list is almost empty and the dates fall back to the board
meeting's.
"""

import argparse
import collections
import json
import logging
import os
import sys
import time

from .earnings_lab import NSE_API, _records, _session

logger = logging.getLogger(__name__)

INTEGRATED = (NSE_API + '/integrated-filing-results?index=equities&type=Integrated%20Filing-%20Financials'
              '&period_ended=all&from_date={a}&to_date={b}&page={page}&size={size}')
OLD = NSE_API + '/corporates-financial-results?index=equities&period=Quarterly&from_date={a}&to_date={b}'
ANNOUNCED = NSE_API + '/corporate-announcements?index=equities&from_date={a}&to_date={b}'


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


def shapes(s):
    """What each list returns: paging, page sizes, fields, categories."""
    out = []
    for size in (20, 100, 1000, 5000):
        for page in (0, 1, 2):
            st, p, n, sec = ask(s, INTEGRATED.format(a='01-11-2026', b='15-11-2026', page=page, size=size))
            rec = _records(p)
            head = {k: v for k, v in p.items() if k != 'data'} if isinstance(p, dict) else type(p).__name__
            out.append(f'integrated size={size} page={page}: {st} {n:,}B {sec}s, {len(rec)} records, {head}, '
                       f"first {rec[0].get('symbol') if rec else None}/{rec[0].get('seq_Id') if rec else None}")
            if size == 1000 and page == 1 and rec:
                out += [f'  record {json.dumps(x)[:900]}' for x in (rec[0], rec[len(rec) // 2])]
                for f in ('type', 'type_Sub', 'consolidated', 'audited', 'qe_Date', 'diff'):
                    out.append(f"  {f}: {collections.Counter(str(x.get(f)) for x in rec).most_common(8)}")
                for f in ('broadcast_Date', 'creation_Date', 'revised_Date'):
                    v = [x.get(f) for x in rec]
                    out.append(f'  {f}: {sum(bool(x) for x in v)} of {len(v)} filled, e.g. {v[:3]}')
    for name, url, a, b in (('old list', OLD, '01-11-2026', '15-11-2026'), ('old list', OLD, '01-08-2024', '15-08-2024'),
                            ('announcements', ANNOUNCED, '12-11-2026', '12-11-2026'),
                            ('announcements', ANNOUNCED, '09-11-2026', '13-11-2026'),
                            ('announcements', ANNOUNCED, '12-08-2024', '12-08-2024')):
        st, p, n, sec = ask(s, url.format(a=a, b=b))
        rec = _records(p)
        out.append(f'{name} {a}..{b}: {st} {n:,}B {sec}s, {len(rec)} records')
        if rec:
            out.append(f'  record {json.dumps(rec[0])[:900]}')
        if name == 'announcements' and rec:
            out.append(f"  desc: {collections.Counter(str(x.get('desc')) for x in rec).most_common(25)}")
            hit = [x for x in rec if 'result' in json.dumps(x).lower()]
            out += [f'  mentions results: {len(hit)}'] + [f'  hit {json.dumps(x)[:700]}' for x in hit[:3]]
    return out


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    text = '\n'.join(shapes(_session()))
    with open(os.path.join(out_dir, 'RESULTS_DATES.md'), 'w') as fh:
        fh.write(text + '\n')
    print(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='research_results')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    run(args.out)


if __name__ == '__main__':
    main()
