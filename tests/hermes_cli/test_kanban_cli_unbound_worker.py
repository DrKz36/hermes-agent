"""Reject an unbound scoped CLI worker before any lifecycle side effect (M1 R2).

Use the real parser, application dispatcher/handlers and SQLite. The synthetic
process boundary is installed by the lab before imports; only external hooks,
workspace cleanup and process liveness are replaced in these DB-only scenarios.
"""
import argparse
import json
import time as real_time
from types import SimpleNamespace

import pytest

from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw

NOW = 2_000_000_000
LOCK = "synthetic-dispatcher:4242"
ACTIONS = ("complete", "block", "schedule", "request-review", "request-changes")
CASES = (*ACTIONS, "complete-force", "review-force", "complete-empty")
ENTRIES = ("command", "handler")


class _Clock:
    def time(self):
        return NOW

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def board(tmp_path, monkeypatch):
    db = tmp_path / "board.db"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    for key in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_KANBAN_BOARD", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(kb, "time", _Clock())
    monkeypatch.setattr(kb, "_fire_task_hook", lambda *a, **kw: None)
    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", lambda *a, **kw: None)
    monkeypatch.setattr(kb, "_kanban_observer_consumed", lambda event: False)
    monkeypatch.setattr(kb, "_cleanup_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(kbw, "_cleanup_worker_tmux", lambda *a, **kw: None)
    # No real worker exists; live-claim controls explicitly override this boundary.
    monkeypatch.setattr(kb, "_worker_alive", lambda *a, **kw: False)
    conn = kbc.connect(db)
    other = kbc.connect(db)
    try:
        yield SimpleNamespace(conn=conn, other=other, db=db)
    finally:
        other.close()
        conn.close()


def successor(b, action):
    tid = kb.create_task(b.conn, title="synthetic lifecycle", assignee="builder", project_id="")
    claim = kb.claim_task
    if action == "request-changes":
        implementation = kb.claim_task(b.conn, tid, claimer=LOCK)
        assert kb.request_review(b.conn, tid, summary="implementation ready", reviewer="reviewer",
                                 expected_run_id=implementation.current_run_id)
        claim = kb.claim_review_task
    old = claim(b.conn, tid, claimer=LOCK)
    assert old is not None
    assert kb.reclaim_task(b.conn, tid, reason="synthetic reclaim",
                           signal_fn=lambda *a: pytest.fail("no real signal allowed"))
    new = claim(b.other, tid, claimer=LOCK)
    assert new is not None and old.current_run_id != new.current_run_id
    assert old.claim_lock == new.claim_lock == LOCK
    return tid, old.current_run_id, new.current_run_id


def state(conn):
    return {table: [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
            for table in ("tasks", "task_runs", "task_events", "task_comments")}


def scope(monkeypatch, tid, run_id):
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", LOCK)
    if run_id is None:
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))


def action_for(case):
    return {"complete-force": "complete", "complete-empty": "complete",
            "review-force": "request-review"}.get(case, case)


def invoke(entry, case, ids, capsys):
    action = action_for(case)
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    cli.build_parser(parser.add_subparsers(dest="command"))
    argv = ["kanban", action]
    if action == "complete":
        argv += ids + ["--result", "" if case == "complete-empty" else "verified result"]
    elif action in ("block", "schedule"):
        argv += [ids[0], "concrete reason"]
        if len(ids) > 1:
            argv += ["--ids", *ids[1:]]
    elif action == "request-review":
        argv += [ids[0], "--summary", "verified implementation", "--reviewer", "reviewer"]
    else:
        argv += [ids[0], "add regression coverage"]
    if case in ("complete-force", "review-force"):
        argv.append("--force")
    args = parser.parse_args(argv)
    capsys.readouterr()
    if entry == "command":
        rc = cli.kanban_command(args)
    else:
        # Direct callers historically supply a Namespace without kanban_action.
        del args.kanban_action
        rc = getattr(cli, "_cmd_" + action.replace("-", "_"))(args)
    output = capsys.readouterr()
    return rc, output


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("run_id", (None, "", "not-an-int", " \t "),
                         ids=("missing", "empty", "malformed", "whitespace"))
def test_unbound_worker_cannot_mutate_successor(
        board, monkeypatch, capsys, record_property, entry, case, run_id):
    tid, old, new = successor(board, action_for(case))
    scope(monkeypatch, tid, run_id)
    before = state(board.conn)
    rc, output = invoke(entry, case, [tid], capsys)
    after = state(board.conn)
    record_property("lifecycle_effect", json.dumps({
        "task": tid, "old_run": old, "successor_run": new, "rc": rc,
        "changed_tables": [name for name in before if before[name] != after[name]],
        "events": [len(before["task_events"]), len(after["task_events"])],
        "comments": [len(before["task_comments"]), len(after["task_comments"])],
    }))
    assert after == before
    assert rc == 1
    assert "HERMES_KANBAN_RUN_ID" in output.err
    assert "cannot prove ownership" in output.err


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("action", ACTIONS)
def test_unbound_refusal_precedes_initialization_and_external_work(
        board, monkeypatch, capsys, entry, action):
    tid, _, _ = successor(board, action)
    scope(monkeypatch, tid, None)
    before = state(board.conn)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("side effect reached")
        pytest.fail("unbound worker reached initialization, connection, goal or mutation")

    for module, name in ((kb, "init_db"), (kbc, "connect"), (kbc, "connect_closing"),
                         (cli, "_goal_gate_error"), (cli, "_profile_author"),
                         (kb, "add_comment"), (kb, "complete_task"), (kb, "block_task"),
                         (kb, "schedule_task"), (kb, "request_review"), (kb, "request_changes")):
        monkeypatch.setattr(module, name, forbidden)
    rc, output = invoke(entry, action, [tid], capsys)
    assert rc == 1 and "HERMES_KANBAN_RUN_ID" in output.err
    assert not calls
    assert state(board.conn) == before


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("action", ("complete", "block", "schedule"))
@pytest.mark.parametrize("identity", ("unbound", "bound"))
def test_worker_bulk_preflight_prevents_partial_mutation(
        board, monkeypatch, capsys, entry, action, identity):
    tid, _, run_id = successor(board, action)
    foreign, _, _ = successor(board, action)
    scope(monkeypatch, tid, None if identity == "unbound" else run_id)
    before = state(board.conn)
    rc, output = invoke(entry, action, [tid, foreign], capsys)
    assert state(board.conn) == before
    assert rc == 1
    assert ("cannot prove ownership" if identity == "unbound" else "scoped to task") in output.err


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("identity", ("worker", "operator"))
def test_legitimate_worker_and_operator_can_finish_lifecycle(
        board, monkeypatch, capsys, entry, action, identity):
    tid, old, new = successor(board, action)
    before = state(board.conn)
    if identity == "worker":
        # int-compatible whitespace remains a readable run id.
        scope(monkeypatch, tid, f" {new} ")
    rc, output = invoke(entry, action, [tid], capsys)
    assert rc == 0, output.err
    task = kb.get_task(board.conn, tid)
    assert task.status == {"complete": "done", "block": "blocked", "schedule": "scheduled",
                           "request-review": "review", "request-changes": "ready"}[action]
    after = state(board.conn)
    assert next(r for r in after["task_runs"] if r["id"] == old) == next(
        r for r in before["task_runs"] if r["id"] == old)
    assert next(r for r in after["task_runs"] if r["id"] == new)["status"] != "running"
    assert len(after["task_events"]) > len(before["task_events"])
    assert len(after["task_comments"]) == len(before["task_comments"]) + (
        1 if action in ("block", "schedule") else 0)
    if action == "request-changes":
        assert task.assignee == "builder"


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("case", ("complete-force", "review-force"))
def test_operator_force_keeps_live_claim_override(board, monkeypatch, capsys, entry, case):
    tid, _, _ = successor(board, action_for(case))
    board.conn.execute("UPDATE tasks SET worker_pid=4242, worker_started_at=? WHERE id=?", (NOW, tid))
    monkeypatch.setattr(kb, "_worker_alive", lambda *a, **kw: True)
    before = state(board.conn)
    rc, _ = invoke(entry, action_for(case), [tid], capsys)
    assert rc == 1
    assert state(board.conn) == before
    rc, output = invoke(entry, case, [tid], capsys)
    assert rc == 0, output.err
    assert kb.get_task(board.conn, tid).status == ("done" if case == "complete-force" else "review")


@pytest.mark.parametrize("action", ("complete", "block", "schedule"))
def test_operator_bulk_keeps_all_requested_cards(board, capsys, action):
    ids = [successor(board, action)[0] for _ in range(2)]
    rc, output = invoke("command", action, ids, capsys)
    assert rc == 0, output.err
    expected = {"complete": "done", "block": "blocked", "schedule": "scheduled"}[action]
    assert all(kb.get_task(board.conn, tid).status == expected for tid in ids)
