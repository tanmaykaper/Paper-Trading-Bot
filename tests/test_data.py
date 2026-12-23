import numpy as np
import pandas as pd

from nsebot.data import YahooProvider, fill_sessions, from_yahoo, sanitize, to_yahoo
from nsebot.engine.market_view import completed_session
from nsebot.universe import CALENDAR_STOCKS


def _yf_like(tickers, n=5, intraday=False):
    """The shape yf.download(group_by='ticker', auto_adjust=True) returns."""
    idx = (pd.date_range('2026-10-01 03:45', periods=n, freq='5min', tz='UTC') if intraday
           else pd.date_range('2026-09-01', periods=n, freq='B'))
    cols = pd.MultiIndex.from_product([tickers, ['Open', 'High', 'Low', 'Close', 'Volume']],
                                      names=['Ticker', 'Price'])
    data = np.tile([100.0, 101.0, 99.0, 100.5, 1000.0], (n, len(tickers)))
    df = pd.DataFrame(data, index=idx, columns=cols)
    df[(tickers[-1], 'Close')] = np.nan            # a ticker Yahoo failed to resolve
    return df


def test_split_and_sanitize_multi_ticker_daily():
    raw = _yf_like(['RELIANCE.NS', 'TCS.NS', 'DEAD.NS'])
    frames = YahooProvider._split(raw, ['RELIANCE.NS', 'TCS.NS', 'DEAD.NS'])
    clean = {s: sanitize(f) for s, f in frames.items()}
    assert clean['RELIANCE'] is not None and len(clean['RELIANCE']) == 5
    assert clean['DEAD'] is None                    # all-NaN close -> dropped, not a crash


def test_intraday_timestamps_become_ist():
    raw = _yf_like(['INFY.NS', 'X.NS'], intraday=True)
    f = sanitize(YahooProvider._split(raw, ['INFY.NS', 'X.NS'])['INFY'], intraday=True)
    assert str(f['datetime'].dt.tz) == 'Asia/Kolkata'
    assert f['datetime'].iloc[0].strftime('%H:%M') == '09:15'


def test_symbol_mapping():
    assert to_yahoo('M&M') == 'M&M.NS' and to_yahoo('^NSEI') == '^NSEI'
    assert from_yahoo('BAJAJ-AUTO.NS') == 'BAJAJ-AUTO'


def _bars(dates, close=100.0):
    return pd.DataFrame({'datetime': pd.DatetimeIndex(dates), 'open': close, 'high': close, 'low': close,
                         'close': close, 'volume': 1e6})


def test_a_day_yahoo_left_blank_in_the_nifty_is_put_back_when_the_big_stocks_traded():
    """22 Dec 2026: every stock had a close, the Nifty had none."""
    days = pd.bdate_range('2026-12-14', '2026-12-23')
    lost = pd.Timestamp('2026-12-22')
    raw = _bars(days, 25_000.0).assign(close=np.arange(25_000.0, 25_008.0), high=26_000.0).set_index('datetime')
    raw.loc[lost, 'close'] = np.nan
    index = sanitize(raw, is_index=True)
    stocks = {s: _bars(days) for s in CALENDAR_STOCKS}
    out, back = fill_sessions(index, stocks)
    assert back == [lost] and list(out['datetime']) == list(days)
    row = out.set_index('datetime').loc[lost]
    assert (row[['open', 'high', 'low', 'close']] == 25_005.0).all() and row['volume'] == 0      # 21 Dec's close
    kept = out[out['datetime'] != lost].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, index)                                  # nothing else touched
    assert fill_sessions(out, stocks)[1] == []
    assert fill_sessions(index, stocks, since='2026-12-23')[1] == []


def test_no_session_is_invented():
    days = pd.bdate_range('2026-12-14', '2026-12-23')
    index = _bars(days[:-1], 25_000.0)                                          # 23 Dec missing
    few = {s: _bars(days) for s in CALENDAR_STOCKS[:3]}                         # three of seven is no majority
    assert fill_sessions(index, few) == (index, [])
    assert fill_sessions(index, {}) == (index, [])                              # the extra fetch failed
    closed = _bars(days).assign(volume=[1e6] * 7 + [0.0]).set_index('datetime')   # a holiday's phantom bar
    assert fill_sessions(index, {s: sanitize(closed) for s in CALENDAR_STOCKS}) == (index, [])
    early = {s: _bars(pd.bdate_range('2026-12-01', '2026-12-22')) for s in CALENDAR_STOCKS}
    assert fill_sessions(index, early) == (index, [])                           # nothing before the index starts


def test_a_blank_today_is_a_session_only_after_the_close():
    days = pd.bdate_range('2026-12-14', '2026-12-22')
    out, _ = fill_sessions(_bars(days[:-1], 25_000.0), {s: _bars(days) for s in CALENDAR_STOCKS})
    assert completed_session(out, now='2026-12-22 14:00') == pd.Timestamp('2026-12-21')
    assert completed_session(out, now='2026-12-22 17:45') == pd.Timestamp('2026-12-22')
