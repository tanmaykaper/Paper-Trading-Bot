"""Which dated earnings sources can the research runner reach, and how far back?

    python -m nsebot.research.earnings_probe --out research_results

A probe, not a study: it measures nothing about returns. An earnings test
needs, for every NSE company and quarter since 2017, the moment the result
became public (to rule out look-ahead) and ideally what it said. This asks
each candidate source for a few windows and prints what came back: status,
record count, fields and the date range covered.
"""

import argparse
import json
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)

UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36')
NSE = 'https://www.nseindia.com'
NSE_WINDOWS = (('01-07-2018', '15-08-2018'), ('01-10-2025', '15-11-2025'))
NSE_ENDPOINTS = {
    'results': '/api/corporates-financial-results?index=equities&period=Quarterly&from_date={a}&to_date={b}',
    'board meetings': '/api/corporate-board-meetings?index=equities&from_date={a}&to_date={b}',
    'announcements': '/api/corporate-announcements?index=equities&from_date={a}&to_date={a}',
}
BSE_ANN = ('https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w?pageno=1&strCat=Result&strPrevDate={a}'
           '&strScrip=&strSearch=P&strToDate={b}&strType=C&subcategory=-1')
BSE_WINDOWS = (('20180801', '20180803'), ('20251103', '20251105'))
YAHOO = ('RELIANCE.NS', 'TCS.NS', 'DIXON.NS', 'KPITTECH.NS', 'CDSL.NS', 'TANLA.NS', 'GRSE.NS', 'ZENTEC.NS')


def _short(x, n=600):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s[:n].replace('\n', ' ').replace('|', '/')


def _records(payload):
    """The list of records inside a JSON payload, whatever it is called."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in ('data', 'Table', 'rows', 'results'):
            if isinstance(payload.get(k), list):
                return payload[k]
    return []


def probe_nse(session=None):
    import requests
    s = session or requests.Session()
    s.headers.update({'User-Agent': UA, 'Accept': 'application/json,text/plain,*/*', 'Referer': f'{NSE}/'})
    rows = []
    try:
        r = s.get(NSE, timeout=30)
        rows.append(('NSE home (cookie)', r.status_code, len(r.content), f'cookies: {sorted(s.cookies.keys())}'))
    except Exception as e:
        rows.append(('NSE home (cookie)', 'error', 0, _short(str(e), 200)))
    sample_xbrl = None
    for name, path in NSE_ENDPOINTS.items():
        for a, b in NSE_WINDOWS:
            what = f'NSE {name} {a}..{b}'
            try:
                r = s.get(NSE + path.format(a=a, b=b), timeout=40)
                recs = _records(r.json()) if r.status_code == 200 else []
                info = f'{len(recs)} records'
                if recs:
                    info += f'; fields {sorted(recs[0].keys())}; first {_short(recs[0], 500)}'
                    if name == 'results' and sample_xbrl is None:
                        sample_xbrl = next((x.get('xbrl') for x in recs if str(x.get('xbrl', '')).startswith('http')),
                                           None)
                rows.append((what, r.status_code, len(r.content), info))
            except Exception as e:
                rows.append((what, 'error', 0, _short(str(e), 200)))
            time.sleep(1.5)
    if sample_xbrl:
        try:
            r = s.get(sample_xbrl, timeout=40)
            rows.append(('NSE XBRL file', r.status_code, len(r.content), f'{sample_xbrl} :: {_short(r.text, 400)}'))
        except Exception as e:
            rows.append(('NSE XBRL file', 'error', 0, _short(str(e), 200)))
    return rows


def probe_bse(session=None):
    import requests
    s = session or requests.Session()
    s.headers.update({'User-Agent': UA, 'Accept': 'application/json,text/plain,*/*',
                      'Referer': 'https://www.bseindia.com/', 'Origin': 'https://www.bseindia.com'})
    rows = []
    for a, b in BSE_WINDOWS:
        what = f'BSE result announcements {a}..{b}'
        try:
            r = s.get(BSE_ANN.format(a=a, b=b), timeout=40)
            payload = r.json() if r.status_code == 200 else {}
            recs = _records(payload)
            info = f'{len(recs)} records on page 1'
            if isinstance(payload, dict):
                info += f'; keys {sorted(payload.keys())}'
            if recs:
                info += f'; fields {sorted(recs[0].keys())}; first {_short(recs[0], 500)}'
            rows.append((what, r.status_code, len(r.content), info))
        except Exception as e:
            rows.append((what, 'error', 0, _short(str(e), 200)))
        time.sleep(1.5)
    return rows


def probe_yahoo(symbols=YAHOO):
    import yfinance as yf
    rows = []
    for sym in symbols:
        try:
            df = yf.Ticker(sym).get_earnings_dates(limit=80)
            if df is None or len(df) == 0:
                rows.append((f'Yahoo earnings dates {sym}', 'empty', 0, ''))
            else:
                nn = {c: int(df[c].notna().sum()) for c in df.columns}
                rows.append((f'Yahoo earnings dates {sym}', 'ok', len(df),
                             f'{df.index.min()} .. {df.index.max()}; non-null {nn}; head {_short(df.head(3).to_string(), 300)}'))
        except Exception as e:
            rows.append((f'Yahoo earnings dates {sym}', 'error', 0, _short(str(e), 200)))
        time.sleep(2)
    try:
        q = yf.Ticker('RELIANCE.NS').quarterly_income_stmt
        cols = list(q.columns) if q is not None else []
        rows.append(('Yahoo quarterly income statement RELIANCE', 'ok' if cols else 'empty', len(cols),
                     f'{cols[-1] if cols else ""} .. {cols[0] if cols else ""}'))
    except Exception as e:
        rows.append(('Yahoo quarterly income statement RELIANCE', 'error', 0, _short(str(e), 200)))
    return rows


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name, fn in (('NSE', probe_nse), ('BSE', probe_bse), ('Yahoo', probe_yahoo)):
        logger.info(f'probing {name}')
        try:
            rows += fn()
        except Exception as e:                      # a probe never fails the job
            rows.append((name, 'error', 0, _short(str(e), 300)))
    md = ['# Earnings data probe', '', '| source | status | size | what came back |', '|---|---|---|---|']
    md += [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in rows]
    text = '\n'.join(md)
    with open(os.path.join(out_dir, 'EARNINGS_PROBE.md'), 'w') as fh:
        fh.write(text + '\n')
    step = os.environ.get('GITHUB_STEP_SUMMARY')
    if step:
        with open(step, 'a') as fh:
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
