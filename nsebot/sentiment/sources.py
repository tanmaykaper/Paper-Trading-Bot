"""Free headline sources, each with an explicit timeout and typed failures.

  GoogleNewsRSS   news.google.com/rss/search, India edition, no key
  YahooNewsSearch Yahoo Finance's search endpoint (news results), no key

Both are undocumented public endpoints that can change or throttle without
notice; that is exactly why every failure is classified here and turned
into a neutral reading by the provider, never raised into the engine.

Failure classes:
  SourceTimeout       the request exceeded its timeout
  SourceRateLimited   HTTP 429 (or 403/503 with a throttling body): the
                      provider stops calling this source for the rest of
                      the run instead of hammering it
  SourceError         anything else (network, HTTP error, unparseable body)
"""

import email.utils
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import quote

from .scoring import Headline

_TAGS = re.compile(r'<[^>]+>')
_UA = 'Mozilla/5.0 (X11; Linux x86_64) nsebot-paper/1.0'


class SourceError(Exception):
    kind = 'unavailable'


class SourceTimeout(SourceError):
    kind = 'timeout'


class SourceRateLimited(SourceError):
    kind = 'rate_limited'


def _get(url, timeout, session=None):
    import requests

    getter = session.get if session is not None else requests.get
    try:
        resp = getter(url, headers={'User-Agent': _UA}, timeout=timeout)
    except requests.Timeout as e:
        raise SourceTimeout(str(e)) from e
    except requests.RequestException as e:
        raise SourceError(str(e)) from e
    if resp.status_code == 429:
        raise SourceRateLimited('HTTP 429')
    if resp.status_code in (403, 503) and 'rate' in (resp.text or '')[:500].lower():
        raise SourceRateLimited(f'HTTP {resp.status_code}')
    if resp.status_code >= 400:
        raise SourceError(f'HTTP {resp.status_code}')
    return resp


class GoogleNewsRSS:
    name = 'google_news'

    def __init__(self, session=None):
        self.session = session

    def fetch(self, symbol, timeout, company=None):
        q = quote(f'{company or symbol} NSE')
        resp = _get(f'https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en', timeout, self.session)
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError as e:
            raise SourceError(f'unparseable RSS: {e}') from e
        out = []
        for item in root.findall('.//item')[:25]:
            title = (item.findtext('title') or '').strip()
            if not title:
                continue
            out.append(Headline(title, _TAGS.sub(' ', item.findtext('description') or '').strip()[:300],
                                _rfc822(item.findtext('pubDate')), (item.findtext('source') or '').strip(),
                                self.name))
        return out


class YahooNewsSearch:
    name = 'yahoo'

    def __init__(self, session=None):
        self.session = session

    def fetch(self, symbol, timeout, company=None):
        resp = _get(f'https://query1.finance.yahoo.com/v1/finance/search?q={quote(symbol)}.NS'
                    f'&quotesCount=0&newsCount=20', timeout, self.session)
        try:
            news = resp.json().get('news') or []
        except ValueError as e:
            raise SourceError(f'unparseable JSON: {e}') from e
        out = []
        for n in news:
            title = (n.get('title') or '').strip()
            ts = n.get('providerPublishTime')
            if not title:
                continue
            pub = datetime.fromtimestamp(int(ts), tz=timezone.utc) if isinstance(ts, (int, float)) else None
            out.append(Headline(title, '', pub, n.get('publisher') or '', self.name))
        return out


def _rfc822(raw):
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


DEFAULT_SOURCES = (YahooNewsSearch, GoogleNewsRSS)
