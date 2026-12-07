"""Integration tests for Member 6 components (LLM config, prompt, CLI, M4/M5 wiring)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = PROJECT_ROOT / "Agent"
TOOL_LAYER_DIR = PROJECT_ROOT / "Tool_Layer"

for path in (str(PROJECT_ROOT), str(AGENT_DIR), str(TOOL_LAYER_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import agent_tools  # noqa: E402
import iteration_logger  # noqa: E402
import llm_config  # noqa: E402
import main as cli_main  # noqa: E402
from graph import build_graph, run_agent  # noqa: E402
from nodes import ASK_TAG, load_system_prompt  # noqa: E402


class FakeToolLLM:
    """Minimal LangChain-compatible fake chat model supporting bind_tools and fallbacks."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def bind_tools(self, _tools):
        return RunnableLambda(self._invoke)

    def invoke(self, messages):
        return self._invoke(messages)

    def with_fallbacks(self, others, **kwargs):
        return RunnableLambda(self._invoke).with_fallbacks(
            [RunnableLambda(o._invoke) for o in others], **kwargs
        )

    def _invoke(self, _messages):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestLLMConfig(unittest.TestCase):
    def test_missing_all_keys_raises_clear_error(self):
        env = {
            "PRIMARY_PROVIDER": "groq",
            "FALLBACK_PROVIDER": "gemini",
            "GROQ_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "GEMINI_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                llm_config.get_llms()
            self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_groq_primary_and_gemini_fallback_configured(self):
        env = {
            "PRIMARY_PROVIDER": "groq",
            "FALLBACK_PROVIDER": "gemini",
            "GROQ_API_KEY": "gsk_test_placeholder",
            "GOOGLE_API_KEY": "AIza_test_placeholder",
            "GOOGLE_GENAI_USE_VERTEXAI": "false",
        }
        with patch.dict(os.environ, env, clear=False):
            primary, fallback = llm_config.get_llms()
            self.assertEqual(type(primary).__name__, "ChatGroq")
            self.assertEqual(type(fallback).__name__, "ChatGoogleGenerativeAI")
            combined = llm_config.get_llm(tools=agent_tools.ALL_TOOLS)
            self.assertTrue(hasattr(combined, "invoke"))

    def test_missing_primary_key_is_not_hidden_by_gemini(self):
        env = {
            "PRIMARY_PROVIDER": "groq",
            "FALLBACK_PROVIDER": "gemini",
            "GROQ_API_KEY": "",
            "GOOGLE_API_KEY": "AIza_test_placeholder",
            "GOOGLE_GENAI_USE_VERTEXAI": "false",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is missing"):
                llm_config.get_llms()

    def test_vertex_express_mode_only_enabled_when_flagged(self):
        env_default = {
            "FALLBACK_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AQ.test_ai_studio_placeholder",
            "GOOGLE_GENAI_USE_VERTEXAI": "false",
        }
        with patch.dict(os.environ, env_default, clear=False):
            llm = llm_config.get_fallback_llm()
            self.assertEqual(type(llm).__name__, "ChatGoogleGenerativeAI")
            self.assertFalse(bool(llm.vertexai))

        env_vertex = {
            "FALLBACK_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AQ.test_express_placeholder",
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
        }
        with patch.dict(os.environ, env_vertex, clear=False):
            llm = llm_config.get_fallback_llm()
            self.assertEqual(type(llm).__name__, "ChatGoogleGenerativeAI")
            self.assertTrue(llm.vertexai)

    def test_unsupported_provider_raises_value_error(self):
        with patch.dict(os.environ, {"PRIMARY_PROVIDER": "unknown_llm"}, clear=False):
            with self.assertRaises(ValueError):
                llm_config.get_primary_llm()


class TestSystemPromptAndIntegration(unittest.TestCase):
    def setUp(self):
        self._orig_log_file = iteration_logger.LOG_FILE
        self._tmp_dir = tempfile.TemporaryDirectory()
        iteration_logger.LOG_FILE = str(Path(self._tmp_dir.name) / "test_iter.log")

    def tearDown(self):
        iteration_logger.LOG_FILE = self._orig_log_file
        self._tmp_dir.cleanup()

    def test_system_prompt_has_required_sections_and_ask_tag(self):
        prompt = load_system_prompt()
        self.assertIn(ASK_TAG, prompt)
        self.assertIn("predict_diabetes_risk", prompt)
        self.assertIn("search_documents", prompt)
        self.assertIn("query_graph", prompt)
        self.assertIn("NOT a doctor", prompt)
        self.assertIn("5 iterations", prompt)

    def test_graph_runs_real_ml_tool_and_stops_early(self):
        patient = {
            "pregnancies": 2,
            "glucose": 148,
            "blood_pressure": 72,
            "skin_thickness": 35,
            "insulin": 0,
            "bmi": 33.6,
            "diabetes_pedigree_function": 0.627,
            "age": 50,
        }
        fake_llm = FakeToolLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "predict_diabetes_risk", "id": "tc1", "args": patient}
                    ],
                ),
                AIMessage(
                    content="Educational estimate: High risk (0.773). Not a medical diagnosis."
                ),
            ]
        )
        result = run_agent(
            "Estimate my diabetes risk.",
            graph=build_graph(fake_llm),
        )
        self.assertEqual(result["action"], "final_answer")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual(result["tool_results"][0]["result"]["status"], "success")
        self.assertEqual(result["tool_results"][0]["result"]["risk_level"], "High")

    def test_runtime_fallback_triggers_on_primary_connection_failure(self):
        primary = FakeToolLLM([ConnectionError("simulated provider connection failure")])
        fallback = FakeToolLLM([AIMessage(content="Educational reply from fallback.")])
        result = run_agent("hello", graph=build_graph(primary, fallback))
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)
        self.assertEqual(result["action"], "final_answer")
        self.assertIn("fallback", result["answer"])

    def test_non_transient_primary_error_does_not_trigger_fallback(self):
        primary = FakeToolLLM([RuntimeError("simulated authentication/configuration error")])
        fallback = FakeToolLLM([AIMessage(content="This must not be used.")])
        result = run_agent("hello", graph=build_graph(primary, fallback))
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 0)
        self.assertIn("language model is unavailable", result["answer"])


class TestCLI(unittest.TestCase):
    def test_cli_handles_empty_help_reset_history_error_and_exit(self):
        fake_graph = FakeToolLLM([])
        turns = iter(["", "/help", "First question", "/reset", "Second question", "exit"])
        calls = []

        def fake_run_agent(user_input, history=None, graph=None):
            calls.append((user_input, len(history or [])))
            if user_input == "Second question":
                return {
                    "answer": "Error occurred",
                    "action": "error",
                    "iterations": 0,
                    "tool_results": [],
                    "messages": list(history or []),
                }
            return {
                "answer": f"Reply to: {user_input}",
                "action": "final_answer",
                "iterations": 1,
                "tool_results": [],
                "messages": list(history or []) + [("user", user_input), ("assistant", "ok")],
            }

        buf = io.StringIO()
        with (
            patch.object(cli_main, "get_default_graph", return_value=fake_graph),
            patch.object(cli_main, "run_agent", side_effect=fake_run_agent),
            patch("builtins.input", side_effect=lambda _prompt="": next(turns)),
            redirect_stdout(buf),
        ):
            rc = cli_main.run_cli()

        output = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Commands:", output)
        self.assertIn("Conversation reset.", output)
        self.assertIn("Reply to: First question", output)
        self.assertEqual(calls, [("First question", 0), ("Second question", 0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
