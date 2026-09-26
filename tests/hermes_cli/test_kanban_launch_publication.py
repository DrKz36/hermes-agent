"""Delayed launch publications belong to the claim that initiated them."""
import json
import os
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_db_workspace as workspace


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(dispatch, "_profile_exists_fn", lambda: lambda name: True)
    monkeypatch.setattr(kb, "_fire_task_hook", lambda *a, **kw: None)
    # The worktree resolver is synthetic; no Git/tmux cleanup belongs to this DB proof.
    monkeypatch.setattr(kb, "_cleanup_workspace", lambda *a, **kw: None)
    hooks = []
    monkeypatch.setattr(kb, "_kanban_observer_consumed", lambda event: event == "on_kanban_worker_spawned")
    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", lambda *a, **kw: hooks.append((a, kw)))
    conn = kbc.connect(tmp_path / "board.db")
    other = kbc.connect(tmp_path / "board.db")
    try:
        yield SimpleNamespace(conn=conn, other=other, root=tmp_path, hooks=hooks)
    finally:
        other.close()
        conn.close()


def rows(conn, task_id, run_id):
    return (dict(conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()),
            dict(conn.execute("SELECT * FROM task_runs WHERE id=?", (run_id,)).fetchone()))


CASES = ("current", "no-pid", "unverified", "reclaim-resolve", "error-resolve",
         "reclaim-spawn", "error-spawn", "reclaim-no-pid", "complete-spawn",
         "workspace-drift", "branch-drift", "hook-reclaim", "current-error",
         "workspace-drift-resolve", "branch-drift-resolve")


@pytest.mark.parametrize("lane", ("ready", "review"))
@pytest.mark.parametrize("case", CASES)
def test_launch_publication_stays_with_original_claim(board, monkeypatch, lane, case):
    b = board
    old_path, new_path = b.root / "old", b.root / "new"
    old_path.mkdir()
    new_path.mkdir()
    task_id = kb.create_task(b.conn, title="launch", assignee="worker",
                             workspace_kind="worktree", workspace_path=str(old_path),
                             branch_name="original", project_id="")
    if lane == "review":
        implementation = kb.claim_task(b.conn, task_id)
        assert kb.request_review(b.conn, task_id, summary="ready", reviewer="worker",
                                 expected_run_id=implementation.current_run_id)
    claimed = []
    successor = []
    snapshots = []
    spawns = []
    pid = os.getpid()
    if case == "unverified":
        monkeypatch.setattr(dispatch, "_process_fingerprint", lambda pid: None)

    def reclaim():
        assert kb.reclaim_task(b.other, task_id, reason="interleaving",
                               signal_fn=lambda *a: pytest.fail("must not signal a process"))
        with kb.write_txn(b.other):
            b.other.execute("UPDATE tasks SET workspace_path=?, branch_name='new-branch' WHERE id=?",
                            (str(new_path), task_id))
        claim = kb.claim_review_task if lane == "review" else kb.claim_task
        new = claim(b.other, task_id)
        assert new is not None
        assert new.current_run_id != claimed[0].current_run_id
        assert new.claim_lock == claimed[0].claim_lock  # same dispatcher, different run
        successor.append(new)
        snapshots.append(rows(b.other, task_id, new.current_run_id))

    def resolve(task, **kw):
        claimed.append(replace(task))
        if case in {"workspace-drift-resolve", "branch-drift-resolve"}:
            with kb.write_txn(b.other):
                if case == "workspace-drift-resolve":
                    b.other.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(new_path), task_id))
                else:
                    b.other.execute("UPDATE tasks SET branch_name='changed' WHERE id=?", (task_id,))
        if case in {"reclaim-resolve", "error-resolve"}:
            reclaim()
        if case == "error-resolve":
            raise RuntimeError("old resolution failed")
        return old_path, "prepared-branch"

    def spawn(task, path):
        spawns.append((replace(task), path))
        if lane == "review":
            assert "sdlc-review" in task.skills
        if case in {"reclaim-spawn", "error-spawn", "reclaim-no-pid"}:
            reclaim()
        if case in {"error-spawn", "current-error"}:
            raise RuntimeError("old spawn failed")
        if case == "complete-spawn":
            assert kb.complete_task(b.other, task_id, result="fast", expected_run_id=task.current_run_id)
        if case in {"workspace-drift", "branch-drift"}:
            with kb.write_txn(b.other):
                if case == "workspace-drift":
                    b.other.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(new_path), task_id))
                else:
                    b.other.execute("UPDATE tasks SET branch_name='changed' WHERE id=?", (task_id,))
        return None if case in {"no-pid", "reclaim-no-pid"} else pid

    monkeypatch.setattr(workspace, "_resolve_worktree_workspace", resolve)
    original_hook = kb._fire_worker_spawned_hook

    def delayed_hook(*args, **kwargs):
        if case == "hook-reclaim":
            # Publication has committed, but a later claim must not rename the hook's origin.
            monkeypatch.setattr(kb, "_terminate_reclaimed_worker",
                                lambda *a, **kw: {"terminated": True})
            reclaim()
        return original_hook(*args, **kwargs)

    monkeypatch.setattr(kb, "_fire_worker_spawned_hook", delayed_hook)
    result = dispatch.DispatchResult()
    dispatch._dispatch_lane_task(
        b.conn, b.conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone(),
        "worker", result, lane=lane, dry_run=False, ttl_seconds=3600, board="synthetic",
        failure_limit=2, spawn_fn=spawn, per_profile_cap=2, per_profile_running={})
    origin = claimed[0]
    if successor:
        assert rows(b.other, task_id, successor[0].current_run_id) == snapshots[0]
        assert not b.conn.execute(
            "SELECT 1 FROM task_events WHERE run_id=? AND kind IN ('spawned','spawn_failed','gave_up','tip_scratch_workspace')",
            (successor[0].current_run_id,)).fetchall()
    if case in {"workspace-drift-resolve", "branch-drift-resolve"}:
        assert not spawns and not result.spawned and not b.hooks
        current = kb.get_task(b.conn, task_id)
        assert current.status == lane and current.current_run_id is None
        ended = b.conn.execute("SELECT ended_at, worker_pid FROM task_runs WHERE id=?",
                               (origin.current_run_id,)).fetchone()
        assert ended["ended_at"] is not None and ended["worker_pid"] is None
    elif case in {"reclaim-resolve", "error-resolve"}:
        assert not spawns
        assert not result.spawned and not b.hooks
    elif case in {"error-spawn", "current-error"}:
        assert not result.spawned and not b.hooks
        if case == "current-error":
            current = kb.get_task(b.conn, task_id)
            assert current.status == lane and current.consecutive_failures == 1
    else:
        run = b.conn.execute("SELECT * FROM task_runs WHERE id=?", (origin.current_run_id,)).fetchone()
        has_pid = case not in {"no-pid", "reclaim-no-pid"}
        assert run["worker_pid"] == (pid if has_pid else None)
        if has_pid:
            assert run["worker_started_at"] == (
                dispatch.UNVERIFIED_WORKER_FINGERPRINT if case == "unverified"
                else dispatch._process_fingerprint(pid))
            event = b.conn.execute("SELECT * FROM task_events WHERE kind='spawned' AND run_id=?",
                                   (origin.current_run_id,)).fetchone()
            assert event is not None
            assert json.loads(event["payload"])["workspace_path"] == str(old_path)
        if case in {"workspace-drift", "branch-drift"}:
            assert not result.spawned and not b.hooks
            assert run["ended_at"] is not None  # retained PID can be reaped safely
        else:
            assert len(result.spawned) == len(b.hooks) == 1
            assert b.hooks[0][1]["run_id"] == origin.current_run_id
            assert b.hooks[0][1]["workspace_path"] == str(old_path)
        if case in {"current", "no-pid", "unverified"}:
            current = kb.get_task(b.conn, task_id)
            assert current.workspace_path == str(old_path)
            assert current.branch_name == "prepared-branch"
            assert current.worker_pid == (pid if has_pid else None)
        if case == "complete-spawn":
            assert kb.get_task(b.conn, task_id).status == "done"
            assert kb.get_task(b.conn, task_id).worker_pid is None
            assert run["ended_at"] is not None


@pytest.mark.parametrize("reclaimed", (False, True))
def test_manual_claim_publishes_only_its_own_workspace(board, monkeypatch, capsys, reclaimed):
    from hermes_cli import kanban
    b = board
    old_path, new_path = b.root / "manual-old", b.root / "manual-new"
    old_path.mkdir()
    new_path.mkdir()
    task_id = kb.create_task(b.conn, title="manual", assignee="worker", project_id="")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(b.root / "board.db"))
    successor = []

    def resolve(task):
        if reclaimed:
            assert kb.reclaim_task(b.other, task_id, reason="interleaving",
                                   signal_fn=lambda *a: pytest.fail("unexpected signal"))
            new = kb.claim_task(b.other, task_id)
            workspace.set_workspace_path(b.other, task_id, new_path)
            successor.append((new.current_run_id, rows(b.other, task_id, new.current_run_id)))
        return old_path

    monkeypatch.setattr(workspace, "resolve_workspace", resolve)
    code = kanban._cmd_claim(SimpleNamespace(task_id=task_id, ttl=3600))
    output = capsys.readouterr()
    if reclaimed:
        assert code != 0
        assert "Claimed " not in output.out
        assert rows(b.other, task_id, successor[0][0]) == successor[0][1]
    else:
        assert code == 0 and "Claimed " in output.out
        assert kb.get_task(b.other, task_id).workspace_path == str(old_path)
