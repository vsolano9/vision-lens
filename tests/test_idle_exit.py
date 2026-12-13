"""Idle exit: a client that never closes stdin (Codex keeps finished subagents' MCP connections open) must not keep
a Vision Lens server alive. Measured 2026-11-20: 105 leaked analyzer servers, 7.7 GB, in one Codex app-server."""
import json
import os
import subprocess
import sys
import time

from PIL import Image

from vision_lens import server  # noqa: E402  (no watcher starts on import: only __main__ starts it)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_idle_exit_waits_for_quiet_and_never_fires_mid_call():
    clock, exits = Clock(), []
    idle = server.IdleExit(60, exit_fn=exits.append, clock=clock)
    clock.now += 59
    assert not idle.due()
    clock.now += 1
    assert idle.due()
    idle.begin()                      # a call in progress is never idle, however long it runs
    clock.now += 1000
    assert not idle.due()
    idle.end()                        # the quiet period restarts when the call ends
    clock.now += 59
    assert not idle.due()
    clock.now += 1
    assert idle.due()
    assert exits == []                # due() only reports; the watcher thread exits


def test_idle_exit_setting():
    assert server.idle_exit_seconds({}) == server.IDLE_EXIT_DEFAULT
    assert server.idle_exit_seconds({server.IDLE_EXIT_ENV: "2.5"}) == 2.5
    assert server.idle_exit_seconds({server.IDLE_EXIT_ENV: "0"}) == 0
    assert server.idle_exit_seconds({server.IDLE_EXIT_ENV: "soon"}) == server.IDLE_EXIT_DEFAULT
    assert server.IdleExit(0).start() is None and server.IdleExit(-1).start() is None


def test_watcher_exits_once_quiet():
    exits = []
    idle = server.IdleExit(0.2, exit_fn=exits.append)
    thread = idle.start()
    thread.join(5)
    assert exits == [0] and not thread.is_alive()


def rpc(proc, message):
    proc.stdin.write((json.dumps(message) + "\n").encode()); proc.stdin.flush()


def read_response(proc, rid):
    while True:
        line = proc.stdout.readline()
        assert line, "server closed stdout before answering"
        msg = json.loads(line)
        if msg.get("id") == rid:
            return msg


def test_server_exits_while_stdin_stays_open(tmp_path):
    """The Codex case without the proxy: stdin is never closed, yet the server leaves after the quiet period."""
    source = tmp_path / "source.png"; Image.new("RGB", (20, 10), "blue").save(source)
    env = {**os.environ, server.IDLE_EXIT_ENV: "1.5"}
    proc = subprocess.Popen([sys.executable, "-B", "-m", "vision_lens.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)
    try:
        rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "idle-test", "version": "1"}}})
        assert "result" in read_response(proc, 1)
        rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                   "params": {"name": "lens_open", "arguments": {"path": str(source)}}})
        opened = read_response(proc, 2)
        assert not opened["result"].get("isError"), opened
        called = time.monotonic()
        assert proc.wait(timeout=20) == 0                        # stdin is still open here
        assert time.monotonic() - called >= 1.4                  # not before the quiet period
        assert '"event": "idle_exit"' in proc.stderr.read().decode()
    finally:
        if proc.poll() is None:
            proc.kill()

