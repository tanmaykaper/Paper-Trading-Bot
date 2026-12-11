"""The earnings probe reports a failing source instead of failing the job."""

from nsebot.research import earnings_probe as ep


def test_every_source_failing_still_writes_a_report(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError('blocked')
    for name in ('probe_nse', 'probe_bse', 'probe_yahoo'):
        monkeypatch.setattr(ep, name, boom)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    md = ep.run(str(tmp_path))
    assert md.count('| error |') == 3 and (tmp_path / 'EARNINGS_PROBE.md').exists()


def test_records_are_found_under_any_usual_key():
    assert ep._records({'data': [1, 2]}) == [1, 2]
    assert ep._records({'Table': [3]}) == [3]
    assert ep._records([4]) == [4]
    assert ep._records({'x': 1}) == []
