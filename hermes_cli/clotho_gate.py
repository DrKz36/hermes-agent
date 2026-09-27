"""Mandatory Clotho launch gates; no discovery or profile access at import time.

This is an error/stale-worker guard, not an attestation against hostile code.
The qualified installation must also be verified before launching its interpreter.
"""
import importlib.util
import os
from pathlib import Path
import sys


def required():
    """A worker or protected profile cannot opt out via plugins.enabled."""
    from hermes_constants import get_hermes_home, get_hermes_home_override, profile_name_for_home

    if "HERMES_KANBAN_TASK" in os.environ:
        return True
    names = {profile_name_for_home(get_hermes_home())}
    # A multiplexed activity owns its home; process env belongs to the launcher.
    if get_hermes_home_override() is None:
        names.update(os.environ.get(key, "").strip() for key in ("HERMES_PROFILE", "HERMES_PROFILE_NAME"))
    return bool(names & {"sol-dev", "relecteur"})


def plugin_root():
    """Only the current home's user plugin; never a CWD/PATH fallback."""
    from hermes_constants import get_hermes_home

    root = (get_hermes_home() / "plugins" / "clotho").resolve(strict=True)
    if not root.is_dir():
        raise ValueError("clotho plugin missing")
    return root


def _preflight_module(root):
    # Load only the stdlib preflight module, without executing register/__init__
    # or writing bytecode. No success cache may leak across profile scopes.
    path = root / "preflight.py"
    spec = importlib.util.spec_from_file_location("_hermes_clotho_preflight", path)
    module = importlib.util.module_from_spec(spec)
    source = path.read_bytes().decode("utf-8-sig")
    exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _deny():
    from hermes_cli.quiet_single_query import exit_single_query

    print("Clotho : lancement refuse par la politique.", file=sys.stderr)
    exit_single_query(3)


def before_load():
    """Refuse before plugin, shell-hook or MCP discovery; never exit 78."""
    try:
        if not required():
            return
        root = plugin_root()
        if _preflight_module(root).preflight(root) is True:
            return
    except (Exception, SystemExit):
        pass  # malformed/missing policy is the same constant refusal
    _deny()


def after_load(discovery_ok, api_mode):
    """Refuse failed registration before taking the session's tool snapshot.

    api_mode is the agent's effective route, which a resumed session (ACP) can
    restore from state.db without reading config: app-server runs its built-in
    tools outside pre_tool_call.
    """
    try:
        if not required():
            return
        if discovery_ok is True and str(api_mode or "").strip().lower() != "codex_app_server":
            from hermes_cli.plugins import get_plugin_manager

            root = plugin_root()
            if _preflight_module(root).loaded_preflight(get_plugin_manager(), root) is True:
                return
    except (Exception, SystemExit):
        pass
    _deny()


def before_app_server_turn():
    """api_mode stays mutable after launch (model switch, runtime restore): refuse each turn."""
    try:
        if not required():
            return
    except (Exception, SystemExit):
        pass
    _deny()
