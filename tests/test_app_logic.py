"""Offline unit tests for core Due Diligence Agent helpers and fault-isolation logic."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_app_module():
    """Import app.py with minimal stubs when optional Space runtime packages are absent."""
    stubs_needed = [
        "gradio",
        "deepagents",
        "deepagents.backends",
        "deepagents.backends.filesystem",
        "langchain_core",
        "langchain_core.tools",
        "langchain_openai",
        "langchain_parallel",
    ]
    installed_stubs = []
    for mod_name in stubs_needed:
        if mod_name in sys.modules:
            continue
        try:
            importlib.import_module(mod_name)
        except ImportError:
            m = types.ModuleType(mod_name)
            if mod_name == "gradio":
                class _DummyCtx:
                    def __init__(self, *a, **kw): pass
                    def __enter__(self): return self
                    def __exit__(self, *a): return False
                    def click(self, *a, **kw): pass
                    def tick(self, *a, **kw): pass
                    def change(self, *a, **kw): pass
                    def load(self, *a, **kw): pass
                    def queue(self, *a, **kw): return self
                    def launch(self, *a, **kw): pass
                for attr in ("Blocks", "Row", "Column", "Tabs", "Tab", "Textbox", "Markdown", "Slider", "Button", "HTML", "State", "Timer", "File", "Dropdown"):
                    setattr(m, attr, _DummyCtx)
                m.update = lambda **kw: kw
            elif mod_name == "deepagents":
                m.create_deep_agent = lambda **kw: None
            elif mod_name == "deepagents.backends.filesystem":
                m.FilesystemBackend = type("FilesystemBackend", (), {"__init__": lambda self, **kw: None})
            elif mod_name == "langchain_core.tools":
                m.tool = lambda fn: fn
            elif mod_name == "langchain_openai":
                m.ChatOpenAI = type("ChatOpenAI", (), {"__init__": lambda self, **kw: None})
            elif mod_name == "langchain_parallel":
                m.ParallelTaskRunTool = type("ParallelTaskRunTool", (), {"__init__": lambda self, **kw: None})
                m.parse_basis = lambda x: {"citations_by_field": {}, "interaction_id": None, "low_confidence_fields": []}
            sys.modules[mod_name] = m
            installed_stubs.append(mod_name)

    return importlib.import_module("app")


APP = _load_app_module()


class TestDueDiligenceAppLogic(unittest.TestCase):
    def test_slugify_and_sandboxed_run_paths(self) -> None:
        self.assertEqual(APP.slugify("Figma, Inc."), "figma-inc")
        self.assertEqual(APP.slugify("   "), "company")
        paths = APP.create_run_paths("Acme Corp.")
        self.assertIn("acme-corp", paths.run_id)
        self.assertEqual(paths.markdown.parent, paths.run_dir)
        self.assertEqual(paths.pdf_zh.name, "final-report.zh.pdf")
        self.assertEqual(paths.pdf_en.name, "final-report.en.pdf")

    def test_resolve_search_provider_auto_fallback(self) -> None:
        with patch.object(APP, "SEARCH_PROVIDER", "auto"):
            with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-key"}, clear=False):
                self.assertEqual(APP.resolve_search_provider(), "tavily")
            with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
                self.assertEqual(APP.resolve_search_provider(), "parallel")

    def test_looks_like_final_report_threshold_and_markers(self) -> None:
        short = "# Due Diligence Report\n## Executive Summary\nToo short."
        self.assertFalse(APP.looks_like_final_report(short))
        valid = "# Due Diligence Report\n## Executive Summary\n" + ("Detailed finding. " * 60)
        self.assertTrue(APP.looks_like_final_report(valid))

    def test_recover_final_report_from_fallback_message(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with patch.object(APP, "REPORTS_ROOT", Path(td)):
                paths = APP.create_run_paths("TestCo")
                paths.run_dir.mkdir(parents=True, exist_ok=True)
                valid_text = "# TestCo 尽职调查报告\n## 执行摘要\n" + ("分析内容。" * 200)
                note = APP.recover_final_report(paths, valid_text)
                self.assertIsNotNone(note)
                self.assertTrue(paths.markdown.exists())

    def test_estimate_progress_percent_bounds(self) -> None:
        self.assertEqual(APP.estimate_progress_percent({"status": "queued"}), 3)
        self.assertEqual(APP.estimate_progress_percent({"status": "initializing"}), 6)
        self.assertEqual(APP.estimate_progress_percent({"status": "completed"}), 100)
        self.assertGreaterEqual(APP.estimate_progress_percent({"status": "rendering"}), 92)

    def test_history_persistence_caps_at_100_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.object(APP, "REPORTS_ROOT", root), patch.object(APP, "HISTORY_INDEX", root / "history.json"):
                for i in range(105):
                    APP.save_history_record({"run_id": f"run-{i:03d}", "created_at": f"2026-12-01T00:{i:03d}"})
                loaded = APP.load_history()
                self.assertEqual(len(loaded), 100)

    def test_research_task_handles_timeout_gracefully(self) -> None:
        import time as _time

        def _slow_search(*_args, **_kwargs):
            _time.sleep(0.3)
            return {}

        with (
            patch.object(APP, "resolve_search_provider", return_value="tavily"),
            patch.object(APP, "invoke_tavily_research", side_effect=_slow_search),
            patch.object(APP, "SEARCH_TASK_TIMEOUT_SECONDS", 0.05),
        ):
            fn = getattr(APP.research_task, "func", APP.research_task)
            res = fn("Figma financials")
            self.assertIn("timed out", res["findings"])
            self.assertIn("low_confidence_warning", res)


if __name__ == "__main__":
    unittest.main()
