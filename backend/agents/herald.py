"""Herald (optional): daily mention count and Sentiment Index from AssetFeed, shown beside a sweep.

Display only. It reads nothing but the instrument name and never changes the cycle context.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import httpx

from ..core.models import AgentResult, AgentStatus
from .base import Agent, CycleContext

log = logging.getLogger("quantpilot.herald")

URL = "https://api.assetfeed.com/api/v2/get_chart_data"
ASSETS = {"XAUUSD": ("commodity", "gold", "Gold"), "BTCUSD": ("crypto", "bitcoin", "Bitcoin")}
DAYS = 7
WINDOWS = (7, 14, 30, 90, 180, 365)  # the API windows from 7 days up; ASSETFEED_DAYS picks one
RETRY_S = 900


class HeraldAgent(Agent):
    name = "Herald"
    role = "Crowd Tone"

    def __init__(self, api_key: str, timeout_s: float = 5.0, transport: Optional[httpx.BaseTransport] = None,
                 clock: Callable[[], float] = time.time, days: str = "") -> None:
        self._api_key = api_key
        self._days = int(days) if days.isdigit() and int(days) in WINDOWS else DAYS
        self._timeout_s = timeout_s
        self._transport = transport
        self._clock = clock
        self._cache: dict[str, tuple[str, float, AgentResult]] = {}  # instrument -> (UTC day, retry at, result)

    def _run(self, ctx: CycleContext) -> AgentResult:
        if ctx.instrument not in ASSETS:
            return self._skip(f"No AssetFeed asset is mapped to {ctx.instrument}.")
        if not self._api_key:
            return self._skip("ASSETFEED_API_KEY is not set.")
        now = self._clock()
        today = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
        cached = self._cache.get(ctx.instrument)
        if cached and cached[0] == today and now < cached[1]:
            return cached[2].model_copy(update={"timestamp": time.time()})
        # Errors are handled here on purpose: an exception would make Agent.run halt the desk.
        try:
            result, complete = self._read(ctx.instrument)
        except httpx.HTTPStatusError as exc:
            result, complete = self._skip(self._explain(exc.response.status_code)), False
        except Exception as exc:  # noqa: BLE001 - a note must never stop the desk
            log.warning("AssetFeed request failed: %s", type(exc).__name__)
            result, complete = self._skip(f"AssetFeed request failed: {type(exc).__name__}."), False
        self._cache[ctx.instrument] = (today, float("inf") if complete else now + RETRY_S, result)
        return result.model_copy()

    def _explain(self, status: int) -> str:
        """Say what to change when the key or the request limit is the problem."""
        if status == 401:
            return "AssetFeed rejected the API key (HTTP 401). Check ASSETFEED_API_KEY."
        if status == 403 and self._days > DAYS:
            return f"AssetFeed did not allow {self._days} days with this key (HTTP 403). Lower ASSETFEED_DAYS."
        if status == 403:
            return "AssetFeed refused the request (HTTP 403). Check ASSETFEED_API_KEY."
        if status == 429:
            return "AssetFeed request limit reached (HTTP 429)."
        return f"AssetFeed returned HTTP {status}."

    def _skip(self, summary: str) -> AgentResult:
        return AgentResult(agent=self.name, status=AgentStatus.SKIP, summary=summary)

    def _series(self, client: httpx.Client, asset_class: str, identifier: str, kind: str) -> dict[str, Optional[float]]:
        resp = client.get(URL, params={"class": asset_class, "identifier": identifier, "kind": kind, "days": self._days})
        resp.raise_for_status()
        return {point["date"]: point["value"] for point in resp.json()["data"]["series"]}

    def _read(self, instrument: str) -> tuple[AgentResult, bool]:
        """Return the note and whether both requests succeeded."""
        asset_class, identifier, label = ASSETS[instrument]
        headers = {"Authorization": f"Bearer {self._api_key}", "User-Agent": "quant-pilot"}
        with httpx.Client(headers=headers, timeout=self._timeout_s, transport=self._transport) as client:
            mentions = self._series(client, asset_class, identifier, "mentions")
            days = sorted(d for d, v in mentions.items() if v is not None)
            if not days:
                return self._skip(f"AssetFeed has no mention figures for {label} yet."), False
            try:
                index: Optional[dict] = self._series(client, asset_class, identifier, "index")
            except Exception as exc:  # noqa: BLE001 - the count is still worth showing
                log.warning("AssetFeed sentiment request failed: %s", type(exc).__name__)
                index = None
        latest = days[-1]
        count = mentions[latest]
        sentiment = None if index is None else index.get(latest)
        if index is None:
            tone = "sentiment unavailable"
        elif sentiment is not None:
            tone = f"sentiment {sentiment} of 100 (0 very bearish, 100 very bullish)"
        elif latest in index:
            tone = "sentiment: too few posts to tell"
        else:
            tone = "no sentiment figure for that day"
        low, high = min(mentions[d] for d in days), max(mentions[d] for d in days)
        summary = f"{label} on {latest}: {count:,} mentions, {tone}. {len(days)} days with data: {low:,} to {high:,}."
        data = {
            "source": "AssetFeed", "asset": identifier, "date": latest, "mentions": count, "sentiment": sentiment,
            "series": [{"date": d, "mentions": mentions[d], "sentiment": None if index is None else index.get(d)}
                       for d in sorted(mentions)],
        }
        return AgentResult(agent=self.name, status=AgentStatus.OK, summary=summary, data=data), index is not None
