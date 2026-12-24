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


SHA_A, SHA_B = "a" * 40, "b" * 40


def fake_git(root, head, loose=None, packed=None):
    git = root / ".git"; git.mkdir(parents=True, exist_ok=True)
    (git / "HEAD").write_text(head + "\n")
    if loose is not None:
        (git / "refs" / "heads").mkdir(parents=True, exist_ok=True)
        (git / "refs" / "heads" / "main").write_text(loose + "\n")
    if packed is not None:
        (git / "packed-refs").write_text(f"# pack-refs with: peeled\n{packed} refs/heads/main\n")


def test_current_commit_reads_branch_packed_detached_and_missing(tmp_path):
    assert server.current_commit(tmp_path / "none") is None                 # no .git: the feature is off
    fake_git(tmp_path / "branch", "ref: refs/heads/main", loose=SHA_A)
    assert server.current_commit(tmp_path / "branch") == SHA_A
    fake_git(tmp_path / "packed", "ref: refs/heads/main", packed=SHA_B)
    assert server.current_commit(tmp_path / "packed") == SHA_B
    fake_git(tmp_path / "detached", SHA_A)
    assert server.current_commit(tmp_path / "detached") == SHA_A
    fake_git(tmp_path / "half", "ref: refs/heads/main", loose="")           # ref file mid-write: unknown
    assert server.current_commit(tmp_path / "half") is None


def commit_watcher(tmp_path, exits, grace=5):
    fake_git(tmp_path, "ref: refs/heads/main", loose=SHA_A)
    clock = Clock()
    idle = server.IdleExit(600, exit_fn=exits.append, clock=clock, grace=grace, commit_every=3,
                           commit_fn=lambda: server.current_commit(tmp_path))
    return clock, idle


def commit(tmp_path, sha):
    fake_git(tmp_path, "ref: refs/heads/main", loose=sha)


def test_new_commit_exits_only_once_quiet_for_the_grace_period(tmp_path):
    exits = []
    clock, idle = commit_watcher(tmp_path, exits)
    clock.now += 10
    assert idle.tick(False) is False and exits == []                        # unchanged commit: never exits
    commit(tmp_path, SHA_B)
    idle.begin()
    clock.now += 100
    idle.tick(False)
    assert exits == []                                                      # never mid-call
    idle.end()
    clock.now += 4
    idle.tick(False)
    assert exits == []                                                      # reply may still be in flight
    clock.now += 3                                                          # next commit check, now past the grace
    assert idle.tick(False) is None and exits == [0]


def test_unreadable_ref_on_one_tick_does_not_exit(tmp_path):
    exits = []
    clock, idle = commit_watcher(tmp_path, exits)
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("")          # mid-commit write
    clock.now += 10
    idle.tick(False)
    assert exits == []
    commit(tmp_path, SHA_A)
    clock.now += 10
    idle.tick(False)
    assert exits == []                                                      # back to the start commit: no exit
    commit(tmp_path, SHA_B)
    clock.now += 10
    idle.tick(False)
    assert exits == [0]


def test_no_git_means_no_commit_exit(tmp_path):
    exits = []
    idle = server.IdleExit(600, exit_fn=exits.append, clock=(clock := Clock()),
                           commit_fn=lambda: server.current_commit(tmp_path))
    clock.now += 100
    idle.tick(False)
    assert exits == []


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


# The quiet period runs from the start of the server, and on a fully loaded machine a start took up to 18 s: this one
# counts as busy until its first call ends.
START = """from vision_lens import server
server.idle.begin()
end = server.idle.end
server.idle.end = lambda: (end(), end())
server.main()"""


def test_server_exits_while_stdin_stays_open(tmp_path):
    """The Codex case without the proxy: stdin is never closed, yet the server leaves after the quiet period."""
    source = tmp_path / "source.png"; Image.new("RGB", (20, 10), "blue").save(source)
    env = {**os.environ, server.IDLE_EXIT_ENV: "1.5"}
    with subprocess.Popen([sys.executable, "-B", "-c", START], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env) as proc:         # closes the pipes on the way out
        try:
            rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "idle-test", "version": "1"}}})
            assert "result" in read_response(proc, 1)
            rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            called = time.monotonic()
            rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                       "params": {"name": "lens_open", "arguments": {"path": str(source)}}})
            opened = read_response(proc, 2)
            assert not opened["result"].get("isError"), opened
            # stdin is still open here. The limit is for a server that never leaves: this one is loading its text model
            # when it exits, and a fully loaded Windows machine then took up to 67 s to end the process.
            assert proc.wait(timeout=240) == 0
            assert time.monotonic() - called >= 1.5                  # not before the quiet period
            assert '"event": "idle_exit"' in proc.stderr.read().decode()
        finally:
            if proc.poll() is None:
                proc.kill()

