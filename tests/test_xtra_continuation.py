"""Regression tests for Xtra queue continuation."""

import asyncio
import base64
import json
import time
from unittest.mock import AsyncMock

from aiosxm.models import Track
from aiosxm.proxy import _find_track
from aiosxm.stream import SxmStream


def _token(recommendation: str) -> str:
    return base64.b64encode(
        json.dumps({"xtra": {"sourceContextId": "channel#context", "recommendationId": recommendation}}).encode()
    ).decode()


async def test_xtra_peek():
    first, second = _token("first"), _token("second")
    limits = {"limited": {"availableForwardSkips": 2, "availableBackwardSkips": 1}}
    client = AsyncMock()
    client.request.side_effect = [
        {"sequenceToken": first, "streams": [{"id": "one"}], "skipLimits": limits},
        {"sequenceToken": second, "streams": [{"id": "two"}], "skipLimits": limits},
    ]
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()
    assert client.request.call_args.kwargs["json"]["trackResumeSupported"] is True
    assert [track.id for track in await stream.next_tracks()] == ["two"]
    request = client.request.call_args.kwargs
    assert request["url"].endswith("/peek")
    assert request["json"]["sequenceToken"] == first
    assert request["json"]["sourceContextId"] == "channel#context"
    assert stream.skip_limits.forward == 2
    assert stream._source["sequenceToken"] == second


async def test_invalid_xtra_token():
    client = AsyncMock()
    client.request.return_value = {"sequenceToken": "invalid!", "streams": []}
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()
    assert await stream.next_tracks() == []
    assert client.request.await_count == 1


async def test_artist_continuation_unchanged():
    client = AsyncMock()
    client.request.side_effect = [
        {"sequenceToken": "artist-token", "streams": [{"id": "one"}]},
        {"streams": [{"id": "two"}]},
    ]
    stream = SxmStream(client, "artist-station", "artist")
    await stream.initialize()
    assert "trackResumeSupported" not in client.request.call_args.kwargs["json"]
    assert [track.id for track in await stream.next_tracks()] == ["two"]
    assert client.request.call_args.kwargs["url"].endswith("/tuneSource")


async def test_proxy_retains_issued_xtra_tracks():
    client = AsyncMock()
    client.request.side_effect = [
        {"sequenceToken": _token("first"), "streams": [{"id": "one"}]},
        {"sequenceToken": _token("second"), "streams": [{"id": "two"}]},
    ]
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()
    await stream.next_tracks()
    original = await _find_track(stream, "one")
    assert original is not None
    assert original.id == "one"
    assert await _find_track(stream, "unknown") is None
    assert client.request.await_count == 2
    assert stream._source["sequenceToken"] == _token("second")


async def test_xtra_peek_same_token_stops():
    token = _token("same")
    client = AsyncMock()
    client.request.side_effect = [
        {"sequenceToken": token, "streams": [{"id": "one"}]},
        {"sequenceToken": token, "streams": [{"id": "two"}]},
    ]
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()

    assert await stream.next_tracks() == []
    assert [track.id for track in stream.tracks] == ["one"]
    assert stream._source["sequenceToken"] == token
    assert client.request.await_count == 2


async def test_xtra_next_tracks_serializes_concurrent_requests():
    first, second, third = _token("first"), _token("second"), _token("third")
    client = AsyncMock()

    async def request(*, method: str, url: str, json: dict) -> dict:
        del method
        if url.endswith("/tuneSource"):
            return {"sequenceToken": first, "streams": [{"id": "one"}]}
        await asyncio.sleep(0)
        if json["sequenceToken"] == first:
            return {"sequenceToken": second, "streams": [{"id": "two"}]}
        if json["sequenceToken"] == second:
            return {"sequenceToken": third, "streams": [{"id": "three"}]}
        msg = f"Unexpected sequence token: {json['sequenceToken']}"
        raise AssertionError(msg)

    client.request.side_effect = request
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()

    batches = await asyncio.gather(stream.next_tracks(), stream.next_tracks())

    assert [[track.id for track in batch] for batch in batches] == [["two"], ["three"]]
    assert stream._source["sequenceToken"] == third


async def test_cached_track_uses_signed_url_expiry_not_cache_age():
    future = int(time.time()) + 3600
    client = AsyncMock()
    stream = SxmStream(client, "channel-xtra", "channel")
    stream._track_cache["old"] = (
        0.0,
        Track(
            id="old",
            title="Old",
            url=f"https://example.test/audio_1000000000-{future}_/master.m3u8",
        ),
    )

    assert stream.find_track("old") is not None


async def test_urlsafe_xtra_token():
    payload = json.dumps(
        {"xtra": {"sourceContextId": "ÿÿ", "recommendationId": "urlsafe"}},
        ensure_ascii=False,
    ).encode()
    token = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    assert "-" in token or "_" in token

    client = AsyncMock()
    client.request.side_effect = [
        {"sequenceToken": token, "streams": [{"id": "one"}]},
        {"sequenceToken": _token("next"), "streams": [{"id": "two"}]},
    ]
    stream = SxmStream(client, "channel-xtra", "channel")
    await stream.initialize()

    assert [track.id for track in await stream.next_tracks()] == ["two"]
