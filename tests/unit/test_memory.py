"""Host memory release after pipeline calls."""

import asyncio
import logging

import pytest

import app.memory as memory
import app.queue as queue


def test_release_collects_trims_and_logs_the_rss(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(memory.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(memory, "_malloc_trim", lambda: lambda pad: calls.append(("trim", pad)))
    sizes = iter([3 * 2**30, 2**30])
    monkeypatch.setattr(memory, "_rss_bytes", lambda: next(sizes))

    with caplog.at_level(logging.INFO, logger="app.memory"):
        memory.release_host_memory("pipeline call")

    assert calls == ["gc", ("trim", 0)]
    assert "after pipeline call: RSS 3072 MiB -> 1024 MiB" in caplog.text


def test_release_without_malloc_trim_still_collects(monkeypatch):
    calls = []
    monkeypatch.setattr(memory.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(memory, "_malloc_trim", lambda: None)

    memory.release_host_memory("model eviction")

    assert calls == ["gc"]


def test_a_failing_release_never_raises(monkeypatch, caplog):
    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(memory.gc, "collect", broken)

    with caplog.at_level(logging.WARNING, logger="app.memory"):
        memory.release_host_memory("pipeline call")

    assert "Host memory release failed after pipeline call: RuntimeError" in caplog.text


def test_the_real_trim_runs_on_this_libc():
    # glibc on the CI runner and in the image; elsewhere the trim is skipped.
    memory.release_host_memory("test")


def test_each_queued_call_releases_memory_after_success_and_failure(monkeypatch):
    reasons = []
    monkeypatch.setattr(queue, "release_host_memory", reasons.append)

    assert asyncio.run(queue.run_in_queue(lambda x: x * 2, 21)) == 42

    def fails():
        raise ValueError("decode failed")

    with pytest.raises(ValueError):
        asyncio.run(queue.run_in_queue(fails))

    assert reasons == ["pipeline call", "pipeline call"]
