"""A scoped worker that cannot name its run writes nothing on the card's runs (M1 R1-bis).

``HERMES_KANBAN_TASK`` is set but ``HERMES_KANBAN_RUN_ID`` is missing or unreadable, so
the worker cannot be told from one whose run was reclaimed. Its heartbeat must not touch
the successor: no claim extension (R1), no ``last_heartbeat_at`` and no ``heartbeat``
event (R1-bis) through the auto-heartbeat bridge, the ``kanban_heartbeat`` tool or the
``hermes kanban heartbeat`` CLI. The tool stays available (``ok`` with
``recorded: false``); bound workers and unscoped operators keep their contracts.
"""
import json
import time as real_time
from types import SimpleNamespace

import pytest

from hermes_cli import kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from tools import kanban_tools as kt

NOW = 2_000_000_000
TTL = kb.DEFAULT_CLAIM_TTL_SECONDS
LOCK = "dispatcher-host:4242"  # one dispatcher claims both runs
BRIDGES = ("auto-heartbeat", "kanban_heartbeat", "cli")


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
        yield SimpleNamespace(conn=conn, other=other, clock=clock)
    finally:
        other.close()
        conn.close()


def reclaimed_to_successor(b):
    """Run A is reclaimed, then the same dispatcher (same lock) claims run B."""
    tid = kb.create_task(b.conn, title="r1-bis", assignee="worker", project_id="")
    old = kb.claim_task(b.conn, tid, ttl_seconds=TTL, claimer=LOCK)
    assert kb.reclaim_task(b.conn, tid, reason="synthetic interleaving",
                           signal_fn=lambda *a: pytest.fail("no worker may be signalled"))
    new = kb.claim_task(b.other, tid, ttl_seconds=TTL, claimer=LOCK)
    assert old.current_run_id != new.current_run_id
    assert old.claim_lock == new.claim_lock == LOCK
    return tid, old, new


def board_state(conn, task_id):
    """Everything a heartbeat could write for this card: task row, every run, every event."""
    return {
        "task": dict(conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()),
        "runs": [dict(r) for r in conn.execute(
            "SELECT * FROM task_runs WHERE task_id=? ORDER BY id", (task_id,))],
        "events": [dict(r) for r in conn.execute(
            "SELECT * FROM task_events WHERE task_id=? ORDER BY id", (task_id,))],
    }


def scope(monkeypatch, task_id, run_id):
    """Worker scope as ``_default_spawn`` injects it; ``run_id`` may be missing or unreadable."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", LOCK)
    if run_id is None:
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))


def heartbeat(bridge, monkeypatch, capsys, task_id, *, explicit_task=False):
    """Run one bridge; returns its native result (bool, tool payload or CLI rc/output)."""
    if bridge == "auto-heartbeat":
        # The bridge is rate limited per process; open the window for this call.
        monkeypatch.setattr(kt, "_auto_heartbeat_last_attempt", float("-inf"))
        return kt.heartbeat_current_worker_from_env()
    if bridge == "kanban_heartbeat":
        args = {"note": "still alive", **({"task_id": task_id} if explicit_task else {})}
        return json.loads(kt._handle_heartbeat(args))
    capsys.readouterr()
    rc = kanban._cmd_heartbeat(SimpleNamespace(task_id=task_id, note="still alive"))
    captured = capsys.readouterr()
    return SimpleNamespace(rc=rc, out=captured.out, err=captured.err)


def record_diff(record_property, before, after):
    """Keep the observed task/run heartbeat columns and event count in the JUnit report."""
    record_property("unbound_heartbeat_effect", json.dumps({
        "task_last_heartbeat_at": [before["task"]["last_heartbeat_at"], after["task"]["last_heartbeat_at"]],
        "task_claim_expires": [before["task"]["claim_expires"], after["task"]["claim_expires"]],
        "run_last_heartbeat_at": [[r["last_heartbeat_at"] for r in before["runs"]],
                                  [r["last_heartbeat_at"] for r in after["runs"]]],
        "events": [len(before["events"]), len(after["events"])],
    }))


@pytest.mark.parametrize("run_id", (None, "not-an-int"), ids=("missing", "malformed"))
@pytest.mark.parametrize("bridge", BRIDGES)
def test_native_unbound_worker_writes_nothing_on_successor(
        board, monkeypatch, capsys, record_property, bridge, run_id):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    before = board_state(b.conn, tid)
    scope(monkeypatch, tid, run_id)
    b.clock.now = NOW + 60
    outcome = heartbeat(bridge, monkeypatch, capsys, tid)
    after = board_state(b.conn, tid)
    record_diff(record_property, before, after)
    assert after == before
    if bridge == "auto-heartbeat":
        assert outcome is False
    elif bridge == "kanban_heartbeat":
        assert outcome.get("ok") is True and outcome.get("task_id") == tid
        assert outcome.get("recorded") is False
    else:
        assert outcome.rc == 0 and "not recorded" in outcome.out


@pytest.mark.parametrize("bridge", BRIDGES)
def test_control_unbound_worker_on_non_running_card_keeps_error_contract(board, monkeypatch, capsys, bridge):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    assert kb.reclaim_task(b.conn, tid, reason="close run B",
                           signal_fn=lambda *a: pytest.fail("no worker may be signalled"))
    before = board_state(b.conn, tid)
    scope(monkeypatch, tid, None)
    b.clock.now = NOW + 60
    outcome = heartbeat(bridge, monkeypatch, capsys, tid)
    assert board_state(b.conn, tid) == before
    if bridge == "auto-heartbeat":
        assert outcome is False
    elif bridge == "kanban_heartbeat":
        assert "could not heartbeat" in outcome.get("error", "")
    else:
        assert outcome.rc == 1 and "cannot heartbeat" in outcome.err


@pytest.mark.parametrize("bridge", BRIDGES)
def test_control_bound_worker_records_its_heartbeat(board, monkeypatch, capsys, bridge):
    b = board
    tid, old, new = reclaimed_to_successor(b)
    scope(monkeypatch, tid, new.current_run_id)
    b.clock.now = NOW + 60
    outcome = heartbeat(bridge, monkeypatch, capsys, tid)
    state = board_state(b.conn, tid)
    runs = {r["id"]: r for r in state["runs"]}
    assert state["task"]["last_heartbeat_at"] == NOW + 60
    assert runs[new.current_run_id]["last_heartbeat_at"] == NOW + 60
    assert runs[old.current_run_id]["last_heartbeat_at"] is None
    beats = [e for e in state["events"] if e["kind"] == "heartbeat"]
    assert [e["run_id"] for e in beats] == [new.current_run_id]
    if bridge == "auto-heartbeat":
        assert outcome is True
    elif bridge == "kanban_heartbeat":
        assert outcome.get("ok") is True and "recorded" not in outcome
    else:
        assert outcome.rc == 0 and "Heartbeat recorded" in outcome.out


@pytest.mark.parametrize("bridge", ("kanban_heartbeat", "cli"))
def test_control_unscoped_operator_keeps_current_run_contract(board, monkeypatch, capsys, bridge):
    """Without a worker scope, an operator heartbeat still lands on the current run."""
    b = board
    tid, old, new = reclaimed_to_successor(b)
    b.clock.now = NOW + 60
    outcome = heartbeat(bridge, monkeypatch, capsys, tid, explicit_task=True)
    state = board_state(b.conn, tid)
    runs = {r["id"]: r for r in state["runs"]}
    assert state["task"]["last_heartbeat_at"] == NOW + 60
    assert runs[new.current_run_id]["last_heartbeat_at"] == NOW + 60
    if bridge == "kanban_heartbeat":
        assert outcome.get("ok") is True and "recorded" not in outcome
    else:
        assert outcome.rc == 0 and "Heartbeat recorded" in outcome.out
