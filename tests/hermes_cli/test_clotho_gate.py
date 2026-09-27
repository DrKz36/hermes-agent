"""Synthetic launch probes: no Hermes startup, discovery, provider or real home.

AST extraction is deliberate: FG requested callsite/exit probes under Clotho's
offline guard without importing the CLI's real startup and activation side effects.
The gate itself is loaded unmodified; only its external boundaries are synthetic.
"""
import ast
import contextlib
import importlib.util
import io
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def function(relative, name, namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    futures = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    exec(compile(ast.Module(body=futures + [node], type_ignores=[]), str(path), "exec", dont_inherit=True), namespace)
    return namespace[name]


def module(name, **values):
    result = ModuleType(name)
    result.__dict__.update(values)
    return result


class ClothoGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="clotho-gates-")
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name) / "profiles" / "sol-dev"
        self.home.mkdir(parents=True)
        self.events = []
        self.state = module("clotho_test_state", events=self.events, loaded=True)
        self.constants = module("hermes_constants", get_hermes_home=lambda: self.home,
                                get_hermes_home_override=lambda: None,
                                profile_name_for_home=lambda home: home.name)
        self.plugins = module("hermes_cli.plugins", get_plugin_manager=lambda: object(),
                              discover_plugins=lambda: self.events.append("discover"),
                              start_background_plugin_discovery=lambda: self.events.append("background"))
        quiet = module("hermes_cli.quiet_single_query", os=os, sys=sys, contextlib=contextlib,
                       KANBAN_WORKER_EXIT_TRAILER="[kanban-worker-exit] rc=")
        function("hermes_cli/quiet_single_query.py", "exit_single_query", quiet.__dict__)
        path = ROOT / "hermes_cli/clotho_gate.py"
        spec = importlib.util.spec_from_file_location("hermes_cli.clotho_gate", path)
        self.gate = importlib.util.module_from_spec(spec)
        exec(compile(path.read_text(encoding="utf-8-sig"), str(path), "exec", dont_inherit=True), self.gate.__dict__)
        modules = {"hermes_cli": module("hermes_cli", __path__=[]), "hermes_constants": self.constants,
                   "hermes_cli.clotho_gate": self.gate, "hermes_cli.quiet_single_query": quiet,
                   "hermes_cli.plugins": self.plugins, "clotho_test_state": self.state}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(os.environ, {"HERMES_HOME": str(self.home)}, clear=True))

    def install_synthetic_policy(self, content=None):
        root = self.home / "plugins/clotho"
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("raise AssertionError('register must not run at preflight')\n", encoding="utf-8")
        (root / "preflight.py").write_text(content or (
            "from clotho_test_state import events, loaded\n"
            "def preflight(root):\n    events.append('before')\n    return True\n"
            "def loaded_preflight(manager, root):\n    events.append('after')\n    return loaded\n"
        ), encoding="utf-8")

    def assert_refused(self, call):
        output = io.StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as raised:
            call()
        self.assertEqual(3, raised.exception.code)
        self.assertNotEqual(78, raised.exception.code)
        self.assertNotIn("private-detail", output.getvalue())
        return output.getvalue()

    def test_missing_plugin_stops_cli_before_plugins_hooks_and_mcp(self):
        namespace = dict(os=os, logger=logging.getLogger(__name__), _AGENT_COMMANDS={"chat"},
                         _apply_safe_mode=lambda args: None, _apply_user_config_bypass=lambda args: None,
                         _guard_noninteractive_user_config=lambda args: None,
                         _is_tui_chat_launch=lambda args: False,
                         _command_has_dedicated_mcp_startup=lambda args: False,
                         _should_background_mcp_startup=lambda args: False)
        startup = function("hermes_cli/main.py", "_prepare_agent_startup", namespace)
        mcp = module("hermes_cli.mcp_startup", set_mcp_server_filter=lambda _: self.events.append("mcp"),
                     get_mcp_server_filter=lambda: None)
        hooks = module("agent.shell_hooks", register_from_config=lambda *a, **k: self.events.append("hooks"))
        config = module("hermes_cli.config", load_config=lambda: {"plugins": {"enabled": []}})
        with patch.dict(sys.modules, {mcp.__name__: mcp, hooks.__name__: hooks, config.__name__: config}):
            self.assert_refused(lambda: startup(SimpleNamespace(command="chat", yolo=False)))
        self.assertEqual([], self.events)

    def test_required_ignores_opt_in_and_handles_profile_scope_and_stale_pins(self):
        for name in ("sol-dev", "relecteur"):
            self.home = self.home.parent / name
            os.environ["HERMES_PROFILE"] = "clotho"
            self.assertTrue(self.gate.required())
        self.home = self.home.parent / "clotho"
        self.assertFalse(self.gate.required())
        self.gate.before_load()  # absent plugin is harmless for an unrelated profile
        os.environ["HERMES_KANBAN_TASK"] = ""  # even malformed worker context must enter the gate
        self.assertTrue(self.gate.required())
        del os.environ["HERMES_KANBAN_TASK"]
        os.environ["HERMES_PROFILE"] = "sol-dev"
        self.assertTrue(self.gate.required())
        self.constants.get_hermes_home_override = lambda: str(self.home)
        self.assertFalse(self.gate.required())  # multiplexed activity owns its home
        self.home = self.home.parent / "relecteur"
        self.assertTrue(self.gate.required())

    def test_policy_errors_and_non_boolean_success_exit_three_with_worker_trailer(self):
        for body in ("return False", "return 1", "raise RuntimeError('private-detail')", "raise SystemExit(78)"):
            with self.subTest(body=body):
                root = self.home / "plugins/clotho"
                root.mkdir(parents=True, exist_ok=True)
                (root / "preflight.py").write_text("def preflight(root):\n    " + body + "\n", encoding="utf-8")
                os.environ["HERMES_KANBAN_TASK"] = "synthetic-card"
                self.assertIn("[kanban-worker-exit] rc=3", self.assert_refused(self.gate.before_load))

    def tool_loader(self):
        events = self.events
        class Registry:
            @property
            def _generation(self):
                events.append("snapshot")
                return 17
        class ReachedTools(Exception):
            pass
        def definitions(**kwargs):
            events.append("definitions")
            raise ReachedTools()
        self.enterContext(patch.dict(sys.modules, {
            "tools.registry": module("tools.registry", registry=Registry()),
            "model_tools": module("model_tools", get_tool_definitions=definitions),
        }))
        load = function("agent/agent_init.py", "_load_tools", {"logger": logging.getLogger(__name__)})
        agent = SimpleNamespace(quiet_mode=True)
        return lambda: load(agent, [], []), agent, ReachedTools

    def test_failed_discovery_stops_before_snapshot(self):
        self.install_synthetic_policy()
        def broken():
            self.events.append("discover")
            raise RuntimeError("synthetic discovery failure")
        self.plugins.discover_plugins = broken
        load, agent, _ = self.tool_loader()
        self.assert_refused(load)
        self.assertEqual(["before", "discover"], self.events)
        self.assertFalse(hasattr(agent, "_tool_snapshot_generation"))

    def test_failed_registration_stops_before_snapshot(self):
        self.install_synthetic_policy()
        self.state.loaded = False
        load, agent, _ = self.tool_loader()
        self.assert_refused(load)
        self.assertEqual(["before", "discover", "after"], self.events)
        self.assertFalse(hasattr(agent, "_tool_snapshot_generation"))

    def test_success_reaches_snapshot_only_after_both_gates_and_rechecks_profile(self):
        self.install_synthetic_policy()
        load, agent, reached = self.tool_loader()
        with self.assertRaises(reached):
            load()
        self.assertEqual(["before", "discover", "after", "snapshot", "definitions"], self.events)
        self.assertEqual(17, agent._tool_snapshot_generation)
        self.home = self.home.parent / "relecteur"  # no inherited success cache
        self.assert_refused(self.gate.before_load)

    def test_app_server_agent_route_stops_before_snapshot(self):
        # A resumed ACP session restores api_mode from state.db without reading config.
        self.install_synthetic_policy()
        for route in ("codex_app_server", " CODEX_APP_SERVER "):
            with self.subTest(route=route):
                self.events.clear()
                load, agent, _ = self.tool_loader()
                agent.api_mode = route
                self.assert_refused(load)
                self.assertEqual(["before", "discover"], self.events)
                self.assertFalse(hasattr(agent, "_tool_snapshot_generation"))
        self.events.clear()
        load, agent, reached = self.tool_loader()
        agent.api_mode = "codex_responses"
        with self.assertRaises(reached):
            load()
        self.assertEqual(["before", "discover", "after", "snapshot", "definitions"], self.events)

    def test_app_server_turn_is_refused_for_protected_profiles_only(self):
        class ReachedSession(Exception):
            pass
        def ensure(agent, messages):
            self.events.append("session")
            raise ReachedSession()
        namespace = {"_ensure_codex_session": ensure, "Any": object, "Dict": dict, "List": list}
        function("agent/codex_runtime.py", "_clotho_app_server_gate", namespace)
        turn = function("agent/codex_runtime.py", "run_codex_app_server_turn", namespace)
        call = lambda: turn(SimpleNamespace(), user_message="u", original_user_message="u",
                            messages=[], effective_task_id="t")
        for name in ("sol-dev", "relecteur"):
            with self.subTest(profile=name):
                self.home = self.home.parent / name
                self.assert_refused(call)  # no plugin needed: app-server is never allowed there
        self.assertEqual([], self.events)
        self.home = self.home.parent / "clotho"
        with self.assertRaises(ReachedSession):
            call()
        os.environ["HERMES_KANBAN_TASK"] = "synthetic-card"
        self.assertIn("[kanban-worker-exit] rc=3", self.assert_refused(call))
        self.assertEqual(["session"], self.events)

    def test_ast_model_tools_gate_is_outside_handler_before_both_discoveries(self):
        tree = ast.parse((ROOT / "model_tools.py").read_text(encoding="utf-8-sig"))
        nodes = {node.value.func.id: node.lineno for node in tree.body
                 if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Name)}
        self.assertLess(nodes["_clotho_before_load"], nodes["discover_builtin_tools"])
        discovery = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "discover_plugins"]
        self.assertTrue(discovery)
        self.assertLess(nodes["_clotho_before_load"], min(discovery))

    def test_explicit_launcher_is_never_silently_replaced(self):
        namespace = dict(os=os, _kb=SimpleNamespace(_IS_WINDOWS=True),
                         _is_windows_batch_shim=lambda p: p.lower().endswith((".cmd", ".bat")),
                         _looks_like_path=lambda p: "/" in p or "\\" in p,
                         _hermes_path_argv=lambda p: [p],
                         _module_hermes_argv=lambda: ["qualified-python", "-m", "hermes_cli.main"],
                         _safe_which_no_cwd=lambda p: "C:/synthetic/hermes.cmd" if p == "shim" else None)
        resolve = function("hermes_cli/kanban_db_dispatch.py", "_resolve_hermes_argv", namespace)
        for name in ("C:/synthetic/hermes.cmd", "C:/synthetic/hermes.BAT", "shim", "missing-launcher"):
            with self.subTest(launcher=name), patch.dict(os.environ, {"HERMES_BIN": name}):
                with self.assertRaises(ValueError):
                    resolve()
        with patch.dict(os.environ, {"HERMES_BIN": "C:/synthetic/hermes.exe"}):
            self.assertEqual(["C:/synthetic/hermes.exe"], resolve())
