"""Herald (optional AssetFeed note) tests. All API responses are mocked."""
from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import httpx
import pytest

from backend.agents.base import CycleContext
from backend.agents.herald import HeraldAgent
from backend.config import Settings
from backend.core import demo_data
from backend.core.events import EventHub
from backend.core.models import AgentStatus
from backend.core.orchestrator import Orchestrator, Services

LAST = date.today() - timedelta(days=2)
DAYS = [(LAST - timedelta(days=6 - i)).isoformat() for i in range(7)]
MENTIONS = [1100, 1400, 1250, 300, 280, 900, 1000]
DEMO_NOW = 1_800_000_000
INDEX = [40, 45, 52, 55, 58, 61, 64]


def api(mentions=MENTIONS, index=INDEX, status=200, index_status=200, calls=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        kind = request.url.params["kind"]
        code = status if kind == "mentions" else index_status
        if code != 200:
            return httpx.Response(code, json={"success": False})
        values = mentions if kind == "mentions" else index
        series = [{"date": d, "value": v} for d, v in zip(DAYS, values)]
        return httpx.Response(200, json={"success": True, "data": {"kind": kind, "days": 7, "series": series}, "meta": None})

    return httpx.MockTransport(handler)


def herald(key: str = "test-key", clock=None, **kw) -> HeraldAgent:
    extra = {"clock": clock} if clock else {}
    return HeraldAgent(key, transport=api(**kw), **extra)


def context(instrument: str = "XAUUSD") -> CycleContext:
    return CycleContext(instrument=instrument, cycle_id="c1", services=None)


def test_asks_for_seven_days_and_reports_the_latest_day():
    calls: list[httpx.Request] = []
    res = herald(calls=calls).run(context())
    assert res.status == AgentStatus.OK
    assert [c.url.params["kind"] for c in calls] == ["mentions", "index"]
    for c in calls:
        assert c.url.path == "/api/v2/get_chart_data"
        assert (c.url.params["class"], c.url.params["identifier"], c.url.params["days"]) == ("commodity", "gold", "7")
        assert c.headers["Authorization"] == "Bearer test-key"
    assert res.data["date"] == DAYS[-1]
    assert (res.data["mentions"], res.data["sentiment"]) == (1000, 64)
    assert f"Gold on {DAYS[-1]}: 1,000 mentions" in res.summary
    assert "sentiment 64 of 100" in res.summary
    assert "7 days with data: 280 to 1,400" in res.summary


def test_bitcoin_uses_the_crypto_slug():
    calls: list[httpx.Request] = []
    herald(calls=calls).run(context("BTCUSD"))
    assert (calls[0].url.params["class"], calls[0].url.params["identifier"]) == ("crypto", "bitcoin")


def test_null_sentiment_on_the_latest_day_is_not_zero_or_an_older_value():
    res = herald(index=[40, 45, 52, None, 58, 61, None]).run(context())
    assert res.data["sentiment"] is None
    assert "too few posts to tell" in res.summary
    assert "of 100" not in res.summary
    assert [row["sentiment"] for row in res.data["series"]] == [40, 45, 52, None, 58, 61, None]


def test_null_mention_day_is_left_out_of_the_range():
    res = herald(mentions=[1100, 1400, None, 300, 280, 900, None]).run(context())
    assert res.data["date"] == DAYS[-2]
    assert res.data["mentions"] == 900
    assert "5 days with data: 280 to 1,400" in res.summary


@pytest.mark.parametrize("kw", [{"status": 401}, {"status": 429}, {"status": 500}, {"mentions": []}, {"mentions": [None] * 7}])
def test_problems_are_a_skip_and_never_halt_the_desk(kw):
    ctx = context()
    res = herald(**kw).run(ctx)
    assert res.status == AgentStatus.SKIP
    assert "test-key" not in res.summary
    assert ctx.halted is False and ctx.outcome == "none"


def test_sentiment_failure_still_shows_the_count():
    res = herald(index_status=422).run(context())
    assert res.status == AgentStatus.OK
    assert "1,000 mentions" in res.summary and "sentiment unavailable" in res.summary


def test_missing_key_makes_no_request():
    calls: list[httpx.Request] = []
    res = herald(key="", calls=calls).run(context())
    assert res.status == AgentStatus.SKIP and "ASSETFEED_API_KEY" in res.summary
    assert calls == []


def test_success_is_cached_for_the_day_and_failure_for_fifteen_minutes():
    now = [1_800_000_000.0]
    ok_calls: list[httpx.Request] = []
    ok = herald(clock=lambda: now[0], calls=ok_calls)
    ok.run(context())
    ok.run(context())
    assert len(ok_calls) == 2
    now[0] += 86_400
    ok.run(context())
    assert len(ok_calls) == 4

    bad_calls: list[httpx.Request] = []
    bad = herald(clock=lambda: now[0], status=500, calls=bad_calls)
    bad.run(context())
    bad.run(context())
    assert len(bad_calls) == 1
    now[0] += 901
    bad.run(context())
    assert len(bad_calls) == 2


def make_services(tmp_path, **kw) -> Services:
    return Services(Settings(db_path=str(tmp_path / "t.db"), anthropic_api_key="", **kw), EventHub())


BASE = ["Scout", "Cartographer", "Hunter", "Analyst", "Guardian", "Executioner", "Chronicler"]


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSETFEED_AGENT", raising=False)
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    assert [a.name for a in make_services(tmp_path).agents] == BASE


def test_switched_on_it_runs_only_with_a_setup_and_changes_nothing(tmp_path, monkeypatch):
    # The demo market builds its candles from the clock: fix it, or the result depends on the time of day.
    monkeypatch.setattr(demo_data, "time", SimpleNamespace(time=lambda: DEMO_NOW))
    def play(enabled: bool):
        services = make_services(tmp_path / str(enabled), assetfeed_agent=enabled, assetfeed_api_key="test-key")
        if enabled:
            next(a for a in services.agents if a.name == "Herald")._transport = api()
        orchestrator = Orchestrator(services)
        assert orchestrator.run_demo_scenario("BTCUSD")["ok"]
        quiet, hit = [], None
        for _ in range(120):
            for instrument, candle in services.feed.advance().items():
                if instrument != "BTCUSD":
                    continue
                ctx = orchestrator.run_pipeline(instrument)
                if ctx.setup is None:
                    quiet.append([r.agent for r in ctx.trace])
                elif hit is None:
                    hit = ctx
            if hit:
                return quiet, hit
        raise AssertionError("the demo scenario produced no setup")

    (tmp_path / "True").mkdir()
    (tmp_path / "False").mkdir()
    _, off = play(False)
    quiet, on = play(True)
    assert all("Herald" not in names for names in quiet)
    names = [r.agent for r in on.trace]
    assert names[-2:] == ["Herald", "Chronicler"]
    assert [n for n in names if n != "Herald"] == [r.agent for r in off.trace]
    assert (on.outcome, on.approved, on.volume) == (off.outcome, off.approved, off.volume)
    assert next(r for r in on.trace if r.agent == "Herald").status == AgentStatus.OK


@pytest.mark.parametrize("setting, days", [("30", "30"), ("10", "7"), ("abc", "7"), ("", "7")])
def test_longer_window_is_used_only_when_the_api_has_it(setting, days):
    calls: list[httpx.Request] = []
    HeraldAgent("test-key", days=setting, transport=api(calls=calls)).run(context())
    assert {c.url.params["days"] for c in calls} == {days}


@pytest.mark.parametrize("status, setting, words", [
    (401, "", "rejected the API key (HTTP 401). Check ASSETFEED_API_KEY"),
    (403, "90", "did not allow 90 days with this key (HTTP 403). Lower ASSETFEED_DAYS"),
    (403, "", "refused the request (HTTP 403). Check ASSETFEED_API_KEY"),
    (429, "", "request limit reached (HTTP 429)"),
])
def test_refusal_says_what_to_do(status, setting, words):
    res = HeraldAgent("test-key", days=setting, transport=api(status=status)).run(context())
    assert words in res.summary


def test_days_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("ASSETFEED_DAYS", "30")
    assert Settings().assetfeed_days == "30"
