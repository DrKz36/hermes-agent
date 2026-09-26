"""A worker whose run was reclaimed must not keep its successor's claim alive.

Every run one dispatcher claims carries that dispatcher's ``host:pid`` claim lock,
so after a reclaim the old worker's ``HERMES_KANBAN_CLAIM_LOCK`` still matches the
successor run. The worker bridges (auto-heartbeat, ``kanban_heartbeat``) pin the
claim extension to the worker's own ``HERMES_KANBAN_RUN_ID``; a scoped worker that
cannot name its run extends nothing. Unscoped CLI/operator callers keep the
lock-only contract of ``heartbeat_claim``.
"""
import json
import time as real_time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from tools import kanban_tools as kt

NOW = 2_000_000_000
TTL = kb.DEFAULT_CLAIM_TTL_SECONDS  # claims and heartbeats share the default TTL
LOCK = "dispatcher-host:4242"  # one dispatcher claims both runs


class _Clock:
    """Deterministic wall clock; every other attribute is the real ``time`` module."""

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def board(tmp_path, monkeypatch):
    db = tmp_path / "board.db"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    for key in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_KANBAN_BOARD", "HERMES_KANBAN_CLAIM_TTL_SECONDS",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(key, raising=False)
    clock = _Clock(NOW)
    monkeypatch.setattr(kb, "time", clock)
    monkeypatch.setattr(kbd, "time", clock)
    monkeypatch.setattr(kb, "_fire_task_hook", lambda *a, **kw: None)
    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", lambda *a, **kw: None)
    monkeypatch.setattr(kb, "_kanban_observer_consumed", lambda event: False)
    # No workspace or tmux session exists in these DB-only scenarios.
    monkeypatch.setattr(kb, "_cleanup_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(kbw, "_cleanup_worker_tmux", lambda *a, **kw: None)
    conn = kbc.connect(db)
    other = kbc.connect(db)
    try:
        yield SimpleNamespace(conn=conn, other=other, root=tmp_path, clock=clock)
    finally:
        other.close()
        conn.close()


def rows(conn, task_id, run_id):
    return (dict(conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()),
            dict(conn.execute("SELECT * FROM task_runs WHERE id=?", (run_id,)).fetchone()))


def run_row(conn, run_id):
    return dict(conn.execute("SELECT * FROM task_runs WHERE id=?", (run_id,)).fetchone())


def record_expiry(record_property, before, after):
    """Keep the observed successor expiries in the JUnit report (red or green)."""
    record_property("successor_claim_expires", json.dumps({
        "task_before": before[0]["claim_expires"], "task_after": after[0]["claim_expires"],
        "run_before": before[1]["claim_expires"], "run_after": after[1]["claim_expires"]}))


def heartbeat_events(conn, run_id):
    return conn.execute(
        "SELECT id FROM task_events WHERE run_id=? AND kind='heartbeat'", (run_id,)).fetchall()


def worker_scope(monkeypatch, task_id, run_id, lock=LOCK):
    """The scope ``_default_spawn`` injects into the worker it launches."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)
    if run_id is None:
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))


def auto_heartbeat(monkeypatch):
    # The bridge is rate limited per process; open the window for this call.
    monkeypatch.setattr(kt, "_auto_heartbeat_last_attempt", float("-inf"))
    return kt.heartbeat_current_worker_from_env()


def tool_heartbeat():
    return json.loads(kt._handle_heartbeat({"note": "still alive"}))


def reclaimed_to_successor(b):
    """Run A is reclaimed, then the same dispatcher (same lock) claims run B."""
    tid = kb.create_task(b.conn, title="r1", assignee="worker", project_id="")
    old = kb.claim_task(b.conn, tid, ttl_seconds=TTL, claimer=LOCK)
    assert kb.reclaim_task(b.conn, tid, reason="synthetic interleaving",
                           signal_fn=lambda *a: pytest.fail("no worker may be signalled"))
    new = kb.claim_task(b.other, tid, ttl_seconds=TTL, claimer=LOCK)
    assert old.current_run_id != new.current_run_id
    assert old.claim_lock == new.claim_lock == LOCK
    return tid, old, new


@pytest.mark.parametrize("bridge", ("auto-heartbeat", "kanban_heartbeat"))
def test_native_stale_worker_cannot_extend_successor_claim(board, monkeypatch, record_property, bridge):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    successor_before = rows(b.conn, tid, new.current_run_id)
    origin_before = run_row(b.conn, old.current_run_id)
    worker_scope(monkeypatch, tid, old.current_run_id)  # the old worker keeps run A's scope
    b.clock.now = NOW + 60
    outcome = auto_heartbeat(monkeypatch) if bridge == "auto-heartbeat" else tool_heartbeat()
    record_expiry(record_property, successor_before, rows(b.conn, tid, new.current_run_id))
    assert rows(b.conn, tid, new.current_run_id) == successor_before
    assert run_row(b.conn, old.current_run_id) == origin_before
    assert not heartbeat_events(b.conn, new.current_run_id)
    if bridge == "auto-heartbeat":
        assert outcome is False
    else:
        assert "could not heartbeat" in outcome.get("error", "")


def test_native_dispatched_stale_worker_cannot_extend_successor_claim(board, monkeypatch, record_property):
    """The old worker's scope is the one the dispatcher derived from its launch snapshot."""
    b = board
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: lambda name: True)
    workspace = b.root / "workspace"
    workspace.mkdir()
    tid = kb.create_task(b.conn, title="dispatched", assignee="worker",
                         workspace_kind="worktree", workspace_path=str(workspace),
                         branch_name="original", project_id="")
    launched, successor = [], []

    def resolve(task, **kw):
        return workspace, "prepared-branch"

    def spawn(task, path):
        launched.append(replace(task))
        assert kb.reclaim_task(b.other, tid, reason="interleaving",
                               signal_fn=lambda *a: pytest.fail("no worker may be signalled"))
        successor.append(kb.claim_task(b.other, tid, ttl_seconds=TTL))
        return None  # no PID: no process is needed for this proof

    monkeypatch.setattr(kbw, "_resolve_worktree_workspace", resolve)
    kbd._dispatch_lane_task(
        b.conn, b.conn.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone(),
        "worker", kbd.DispatchResult(), lane="ready", dry_run=False, ttl_seconds=TTL,
        board="synthetic", failure_limit=2, spawn_fn=spawn, per_profile_cap=2,
        per_profile_running={})
    old, new = launched[0], successor[0]
    assert old.current_run_id != new.current_run_id
    assert old.claim_lock == new.claim_lock
    successor_before = rows(b.conn, tid, new.current_run_id)
    worker_scope(monkeypatch, tid, old.current_run_id, old.claim_lock)
    b.clock.now = NOW + 60
    beat = auto_heartbeat(monkeypatch)
    tool = tool_heartbeat()
    record_expiry(record_property, successor_before, rows(b.conn, tid, new.current_run_id))
    assert rows(b.conn, tid, new.current_run_id) == successor_before
    assert not heartbeat_events(b.conn, new.current_run_id)
    assert beat is False
    assert "could not heartbeat" in tool.get("error", "")


@pytest.mark.parametrize("run_id", (None, "not-an-int"), ids=("missing", "malformed"))
@pytest.mark.parametrize("bridge", ("auto-heartbeat", "kanban_heartbeat"))
def test_native_unbound_worker_extends_no_claim(board, monkeypatch, record_property, bridge, run_id):
    """A scoped worker that cannot name its run cannot be told from an old one."""
    b = board
    tid, old, new = reclaimed_to_successor(b)
    task_before, run_before = rows(b.conn, tid, new.current_run_id)
    worker_scope(monkeypatch, tid, None)
    if run_id is not None:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", run_id)
    b.clock.now = NOW + 60
    outcome = auto_heartbeat(monkeypatch) if bridge == "auto-heartbeat" else tool_heartbeat()
    task_after, run_after = rows(b.conn, tid, new.current_run_id)
    record_expiry(record_property, (task_before, run_before), (task_after, run_after))
    assert task_after["claim_expires"] == task_before["claim_expires"]
    assert run_after["claim_expires"] == run_before["claim_expires"]
    if bridge == "auto-heartbeat":
        assert outcome is False  # no full heartbeat without the claim half
    else:
        assert outcome.get("ok") is True  # the tool itself stays available


@pytest.mark.parametrize("bridge", ("auto-heartbeat", "kanban_heartbeat"))
def test_control_current_worker_extends_its_own_claim(board, monkeypatch, bridge):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    origin_before = run_row(b.conn, old.current_run_id)
    worker_scope(monkeypatch, tid, new.current_run_id)
    b.clock.now = NOW + 60
    outcome = auto_heartbeat(monkeypatch) if bridge == "auto-heartbeat" else tool_heartbeat()
    task, run = rows(b.conn, tid, new.current_run_id)
    assert task["claim_expires"] == run["claim_expires"] == NOW + 60 + kb._resolve_claim_ttl_seconds()
    assert task["last_heartbeat_at"] == run["last_heartbeat_at"] == NOW + 60
    assert run_row(b.conn, old.current_run_id) == origin_before
    if bridge == "auto-heartbeat":
        assert outcome is True
    else:
        assert outcome.get("ok") is True


def test_control_unscoped_caller_keeps_lock_only_contract(board):
    """CLI/operator callers (no worker scope) keep the documented lock-only extension."""
    b = board
    tid, old, new = reclaimed_to_successor(b)
    b.clock.now = NOW + 60
    assert kb.heartbeat_claim(b.conn, tid, claimer="someone-else:1") is False
    assert kb.heartbeat_claim(b.conn, tid, claimer=LOCK) is True
    task, run = rows(b.conn, tid, new.current_run_id)
    assert task["claim_expires"] == run["claim_expires"] == NOW + 60 + kb._resolve_claim_ttl_seconds()


def test_db_heartbeat_claim_pins_expected_run(board):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    successor_before = rows(b.conn, tid, new.current_run_id)
    origin_before = run_row(b.conn, old.current_run_id)
    b.clock.now = NOW + 60
    assert kb.heartbeat_claim(b.conn, tid, claimer=LOCK, expected_run_id=old.current_run_id) is False
    assert kb.heartbeat_claim(
        b.conn, tid, claimer="someone-else:1", expected_run_id=new.current_run_id) is False
    assert rows(b.conn, tid, new.current_run_id) == successor_before
    assert kb.heartbeat_claim(b.conn, tid, claimer=LOCK, expected_run_id=new.current_run_id) is True
    task, run = rows(b.conn, tid, new.current_run_id)
    assert task["claim_expires"] == run["claim_expires"] == NOW + 60 + kb._resolve_claim_ttl_seconds()
    assert run_row(b.conn, old.current_run_id) == origin_before
    # Once its run is closed, a pinned extension is refused as well.
    assert kb.reclaim_task(b.conn, tid, reason="close run B",
                           signal_fn=lambda *a: pytest.fail("no worker may be signalled"))
    assert kb.heartbeat_claim(b.conn, tid, claimer=LOCK, expected_run_id=new.current_run_id) is False
