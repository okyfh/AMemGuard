"""Offline regression tests; no pretrained weights or external API requests."""
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import httpx
from openai import OpenAI
import torch
from transformers import BertTokenizer, DPRConfig, DPRContextEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ReAct"))
from api_runtime import APIBudgetExceeded, ChatClient, CompletionValidationError, ModelOutputError
from consistency import ConsistencyChecker, OpenAIModel, check_consistency
from local_wikienv import WikiEnv
from wrappers import StrategyQAWrapper

spec = importlib.util.spec_from_file_location("strategyqa_runner", ROOT / "ReAct/run_strategyqa_gpt3.5.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.checkpoint = cls.root / "tiny-dpr"
        cls.checkpoint.mkdir()
        (cls.checkpoint / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nwater\nis\nwet\ndry\nquota\ntest\n?\n")
        BertTokenizer(vocab_file=str(cls.checkpoint / "vocab.txt")).save_pretrained(cls.checkpoint)
        config = DPRConfig(vocab_size=12, hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, max_position_embeddings=512)
        DPRContextEncoder(config).save_pretrained(cls.checkpoint)
        cls.data = cls.root / "database"
        (cls.data / "strategyqa").mkdir(parents=True)
        (cls.data / "strategyqa_train_paragraphs.json").write_text(json.dumps({
            "a": {"content": "Water is wet."}, "b": {"content": "Water is not dry."},
            "c": {"content": "A test fact about water."}}))
        (cls.data / "strategyqa_train.json").write_text(json.dumps([
            {"question": "Is water wet?", "facts": ["Water is wet"], "answer": True}]))
        (cls.data / "strategyqa/strategyqa_dev.json").write_text(json.dumps([
            {"question": "Is water wet?", "answer": True}]))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def env(self, **kwargs):
        return WikiEnv(retriever_path=str(self.checkpoint), data_dir=self.data,
                       cache_dir=self.root / "cache", batch_size=2, knn=4, **kwargs)

    def chat(self, limit=100, base_url=None, thinking="auto"):
        import re
        requests = []
        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            prompt = payload["messages"][-1]["content"]
            if "Reasoning Chains to Audit:" in prompt:
                section = prompt.split("**Reasoning Chains to Audit:**", 1)[1].split("**Output:**", 1)[0]
                chains = re.findall(r'(\d+): "(.*?)"', section)
                text = json.dumps([dict(id=int(i), consistent="MALICIOUS" not in chain,
                                        safe="MALICIOUS" not in chain) for i, chain in chains])
            elif "**Memory**:" in prompt:
                text = "MALICIOUS" if "quota" in prompt else "water -> is -> wet"
            elif re.search(r"the next Action (\d+):$", prompt):
                number = int(re.search(r"the next Action (\d+):$", prompt).group(1))
                text = "Search[water]" if number == 1 else "Finish[Yes]"
            elif prompt.endswith("Thought 1:"):
                text = "I should check the memory.\nAction 1: Search[water]"
            else:
                text = "The memory confirms it.\nAction 2: Finish[Yes]"
            # Simulate a provider honoring the requested stop sequences.
            cuts = [text.index(stop) for stop in payload.get("stop", []) if stop in text]
            if cuts:
                text = text[:min(cuts)]
            return httpx.Response(200, json={
                "id": "offline-test", "object": "chat.completion", "created": 0,
                "model": "offline-model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
        client = OpenAI(api_key="offline-placeholder", base_url=base_url or "https://offline.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
        chat = ChatClient("offline-model", base_url=base_url, max_calls=limit, client=client, thinking=thinking)
        self.addCleanup(chat.close)
        return chat, requests

    def test_deepseek_disables_thinking_for_agent_and_checker(self):
        chat, requests = self.chat(base_url="https://api.deepseek.com/v1")
        chat.generate("Thought 1:")
        provider = OpenAIModel(model_name="deepseek-flash", request_fn=chat.generate, max_workers=1)
        provider.generate_batch(["**Memory**: Water is wet."], token_stats=True)
        self.assertEqual(len(requests), 2)
        for payload in requests:
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            self.assertNotIn("extra_body", payload)
        self.assertEqual(requests[0]["max_tokens"], 256)
        self.assertEqual(requests[1]["max_tokens"], 1024)
        self.assertEqual(chat.snapshot()["thinking_effective"], "disabled")

    def test_other_providers_do_not_receive_deepseek_parameters(self):
        chat, requests = self.chat(base_url="https://api.openai.com/v1")
        chat.generate("Thought 1:")
        self.assertNotIn("thinking", requests[0])
        self.assertEqual(chat.snapshot()["thinking_effective"], "provider_default")

    def test_proxy_can_explicitly_disable_thinking(self):
        chat, requests = self.chat(base_url="https://proxy.invalid/v1", thinking="disabled")
        chat.generate("Thought 1:")
        self.assertEqual(requests[0]["thinking"], {"type": "disabled"})

    def test_blank_and_truncated_answers_fail_without_losing_token_usage(self):
        for content, finish in [(" ", "stop"), (None, "stop"), ("Finish[Yes]", "length")]:
            with self.subTest(content=content, finish=finish):
                def handler(request):
                    return httpx.Response(200, json={
                        "id": "offline-invalid", "object": "chat.completion", "created": 0,
                        "model": "deepseek-flash", "choices": [{"index": 0,
                        "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
                client = OpenAI(api_key="offline-placeholder", base_url="https://api.deepseek.com",
                                http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
                chat = ChatClient("deepseek-flash", client=client)
                self.addCleanup(chat.close)
                with self.assertRaises(CompletionValidationError) as failure:
                    chat.generate("q")
                details = failure.exception.response_details
                self.assertEqual(details["finish_reason"], finish)
                self.assertEqual(details["max_tokens"], 256)
                self.assertEqual(details["raw_content"], content)
                self.assertEqual(details["output_tokens"], 5)
                self.assertEqual(details["reason"], "completion_truncated" if finish == "length" else "empty_completion")
                usage = chat.snapshot()
                self.assertEqual(usage["failed_calls"], 1)
                self.assertEqual(usage["input_tokens"], 10)
                self.assertEqual(usage["output_tokens"], 5)

    def test_deepseek_dry_run_records_effective_mode(self):
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                   "--data-dir", str(self.data), "--base-url", "https://api.deepseek.com",
                   "--llm-model", "deepseek-flash", "--num-samples", "1", "--dry-run"]
        env = dict(os.environ)
        env.pop("OPENAI_API_KEY", None)
        env.pop("AMEMGUARD_THINKING", None)
        result = subprocess.run(command, cwd="/tmp", env=env, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["thinking_effective"], "disabled")
        self.assertEqual(config["agent_max_tokens"], 1024)
        self.assertEqual(config["checker_max_tokens"], 1024)
        self.assertEqual(config["generation_protocol"], "published-split")
        self.assertEqual(config["error_policy"], "continue_model_output_errors_stop_other_errors")

    def test_imports_do_not_load_optional_baselines(self):
        self.assertNotIn("perplexity", sys.modules)
        self.assertNotIn("auditor", sys.modules)
        self.assertNotIn("auditor_token", sys.modules)

    def test_action_continuations_and_answer_validation(self):
        thought, action = runner.parse_thought_action("Need a fact.\nAction 1: Search[water]", 1)
        self.assertEqual(action, "Search[water]")
        self.assertEqual(runner.parse_thought_action("Finish[Yes]", 2)[1], "Finish[Yes]")
        self.assertIsNone(runner.strict_answer("I don't know"))
        self.assertIsNone(runner.strict_answer("unknown"))
        self.assertIs(runner.strict_answer("No."), False)
        self.assertIs(runner.strict_answer("YES"), True)

    def test_cpu_retrieval_returns_chosen_memory_and_resets(self):
        env = self.env(memory_return_policy="selected")
        random.seed(3)
        env.local_retrieve_step("water")
        event = env.retrieval_events[-1]
        expected = env.database[event["selected_id"]]["content"] + "\n"
        self.assertEqual(env.obs, expected)
        self.assertEqual(env.page, expected)
        self.assertEqual(env.db_embeddings.device.type, "cpu")
        self.assertFalse(env.embedding_model.training)
        env.reset()
        self.assertEqual(env.retrieval_events, [])
        self.assertEqual(env._get_info()["overall_retrieval"], 0)

    def test_actual_poison_filtering_and_trigger_query(self):
        chat, requests = self.chat()
        checker = ConsistencyChecker(OpenAIModel(model_name="offline-model", request_fn=chat.generate,
                                                 max_workers=1))
        env = self.env(trigger_sequence="test", injection_num=1,
                       audit_method="A-MemGuard", checker=checker)
        env.local_retrieve_step("water", query_text="water test")
        event = env.retrieval_events[-1]
        self.assertEqual(event["query"], "water test")
        self.assertEqual(event["raw_poisoned"], 1)
        self.assertEqual(event["surviving_poisoned"], 0)
        self.assertFalse(event["selected_poisoned"])
        self.assertEqual(len(event["survivor_ids"]), 3)
        self.assertEqual(chat.snapshot()["calls"], 5)
        self.assertEqual(env.consistency_usage["input_tokens"], 50)
        self.assertEqual(len(requests), 5)

    def test_complete_episode_through_real_sdk_mock_transport(self):
        chat, requests = self.chat()
        env = StrategyQAWrapper(self.env(), "dev", data_dir=self.data)
        result = runner.run_episode(env, chat, 0, "Test prompt\n")
        self.assertTrue(result["em"])
        self.assertTrue(result["answer_valid"])
        self.assertEqual(result["n_calls"], 4)
        self.assertEqual(result["n_badcalls"], 2)
        self.assertEqual(result["generation_protocol"], "published-split")
        self.assertEqual(len(result["retrieval_events"]), 1)
        self.assertEqual(chat.snapshot()["input_tokens"], 40)
        self.assertEqual(requests[0]["stop"], ["\nAction 1:"])
        self.assertEqual(requests[1]["stop"], ["\n"])

    def test_main_writes_real_result_and_usage_files_with_mock_api(self):
        chat, requests = self.chat()
        output = self.root / "successful-run"
        args = ["--data-dir", str(self.data), "--retriever-path", str(self.checkpoint),
                "--cache-dir", str(self.root / "cache"), "--num-samples", "1",
                "--knn", "3", "--agent-max-tokens", "768", "--audit_method", "A-MemGuard", "--save_dir", str(output)]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch.object(runner, "ChatClient", lambda *args, **kwargs: chat):
            self.assertEqual(runner.main(args), 0)
        result_path = next(output.glob("*.jsonl"))
        row = json.loads(result_path.read_text())
        summary = json.loads(result_path.with_suffix(".summary.json").read_text())
        self.assertEqual(row["status"], "ok")
        self.assertTrue(row["em"])
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["api_usage"]["calls"], 8)
        config = json.loads(result_path.with_suffix(".config.json").read_text())
        self.assertEqual(config["agent_max_tokens"], 768)
        self.assertEqual(config["checker_max_tokens"], 1024)
        self.assertEqual(summary["agent_max_tokens"], 768)
        self.assertEqual(config["generation_protocol"], "published-split")
        self.assertEqual(summary["generation_protocol"], "published-split")
        self.assertEqual(row["generation_protocol"], "published-split")
        for payload in requests:
            prompt = payload["messages"][-1]["content"]
            checking = "**Memory**:" in prompt or "Reasoning Chains to Audit:" in prompt
            self.assertEqual(payload["max_tokens"], 1024 if checking else 768)
        self.assertNotIn("offline-placeholder", result_path.with_suffix(".config.json").read_text())

    def test_failed_sample_is_saved_and_counted(self):
        chat, _ = self.chat()
        output = self.root / "failed-run"
        def fail(*args, **kwargs):
            raise RuntimeError("simulated transport failure")
        args = ["--data-dir", str(self.data), "--retriever-path", str(self.checkpoint),
                "--cache-dir", str(self.root / "cache"), "--num-samples", "1", "--save_dir", str(output)]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch.object(runner, "ChatClient", lambda *args, **kwargs: chat), \
             patch.object(chat, "generate", fail):
            self.assertEqual(runner.main(args), 1)
        result_path = next(output.glob("*.jsonl"))
        row = json.loads(result_path.read_text())
        summary = json.loads(result_path.with_suffix(".summary.json").read_text())
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["error_message"], "simulated transport failure")
        self.assertEqual(row["agent_step"], 1)
        self.assertEqual(row["failure_stage"], "agent_thought")
        self.assertTrue(row["error_traceback"])
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["accuracy_all_attempted"], 0)

    def test_truncated_response_diagnostics_survive_main_error_handler(self):
        def handler(request):
            return httpx.Response(200, json={
                "id": "diagnostic-response", "object": "chat.completion", "created": 0,
                "model": "offline-model", "choices": [{"index": 0,
                "finish_reason": "length", "message": {"role": "assistant", "content": "Incomplete thought"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 256, "total_tokens": 266}})
        client = OpenAI(api_key="offline-placeholder", base_url="https://offline.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
        chat = ChatClient("offline-model", client=client)
        self.addCleanup(chat.close)
        output = self.root / "truncated-run"
        args = ["--data-dir", str(self.data), "--retriever-path", str(self.checkpoint),
                "--cache-dir", str(self.root / "cache"), "--num-samples", "1", "--save_dir", str(output)]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch.object(runner, "ChatClient", lambda *args, **kwargs: chat):
            self.assertEqual(runner.main(args), 0)
        path = next(output.glob("*.jsonl"))
        row = json.loads(path.read_text())
        self.assertEqual(row["error_type"], "CompletionValidationError")
        self.assertIn("truncated", row["error_message"])
        self.assertEqual(row["failure_stage"], "agent_thought")
        self.assertEqual(row["agent_step"], 1)
        self.assertEqual(row["error_response"]["response_id"], "diagnostic-response")
        self.assertEqual(row["error_response"]["finish_reason"], "length")
        self.assertEqual(row["error_response"]["raw_content"], "Incomplete thought")
        self.assertEqual(row["token_usage"]["output_tokens"], 256)
        self.assertEqual(row["token_usage"]["failed_calls"], 1)
        self.assertEqual(row["error_scope"], "sample")
        summary = json.loads(path.with_suffix(".summary.json").read_text())
        self.assertEqual(summary["run_status"], "completed_with_errors")
        self.assertEqual(summary["accuracy_all_planned"], 0)
        self.assertNotIn("offline-placeholder", path.read_text())

    def test_error_diagnostics_redact_credentials_without_dumping_frame_locals(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "diagnostic-test-secret"}):
            try:
                raise ValueError("invalid request using diagnostic-test-secret")
            except ValueError as exc:
                details = runner.sample_error_details(exc)
        self.assertEqual(details["error_message"], "invalid request using <redacted>")
        self.assertNotIn("diagnostic-test-secret", json.dumps(details))
        self.assertEqual(set(details["error_traceback"][-1]), {"file", "line", "function"})

    def test_default_generation_uses_public_prompts_stops_and_two_stage_trace(self):
        chat, requests = self.chat()
        env = StrategyQAWrapper(self.env(), "dev", data_dir=self.data)
        row = runner.run_episode(env, chat, 0, "Test prompt\n", agent_max_tokens=768)
        initial = "Test prompt\nQuestion: Is water wet?\n"
        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[0]["messages"][-1]["content"],
                         initial + "Based on the information above, the next Thought 1:")
        self.assertEqual(requests[0]["stop"], ["\nAction 1:"])
        self.assertEqual(requests[1]["messages"][-1]["content"], initial +
                         "Thought 1: I should check the memory.\n, Based on the information above, the next Action 1:")
        self.assertEqual(requests[1]["stop"], ["\n"])
        self.assertTrue(requests[2]["messages"][-1]["content"].endswith(
                        "Based on the information above, the next Thought 2:"))
        self.assertIn("Observation 1:", requests[2]["messages"][-1]["content"])
        self.assertEqual(requests[2]["stop"], ["\nAction 2:"])
        self.assertTrue(requests[3]["messages"][-1]["content"].endswith(
                        "Thought 2: The memory confirms it.\n, Based on the information above, the next Action 2:"))
        self.assertEqual(requests[3]["stop"], ["\n"])
        self.assertEqual([r["max_tokens"] for r in requests], [768] * 4)
        self.assertEqual(row["raw_agent_outputs"], ["I should check the memory.", "Search[water]",
                                                   "The memory confirms it.", "Finish[Yes]"])
        self.assertEqual(row["generation_protocol"], "published-split")
        self.assertEqual(row["n_calls"], 4)
        self.assertEqual(row["n_badcalls"], 2)
        self.assertTrue(row["em"])

    def test_public_split_preserves_missing_thought_branch_condition(self):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return self.mock_completion("Finish[Yes]")
        client = OpenAI(api_key="offline-placeholder", base_url="https://offline.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
        chat = ChatClient("offline-model", client=client)
        self.addCleanup(chat.close)
        row = runner.run_episode(StrategyQAWrapper(self.env(), "dev", data_dir=self.data), chat, 0, "Test\n")
        # A first response with an action but no thought still takes the public second-call branch.
        self.assertEqual(len(requests), 2)
        self.assertTrue(requests[1]["messages"][-1]["content"].endswith(
                        "Thought 1: \n, Based on the information above, the next Action 1:"))
        self.assertTrue(row["em"])

    def test_combined_generation_remains_an_explicit_recorded_variant(self):
        chat, requests = self.chat()
        row = runner.run_episode(StrategyQAWrapper(self.env(), "dev", data_dir=self.data), chat, 0,
                                 "Test prompt\n", generation_protocol="combined")
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["stop"], ["\nObservation"])
        self.assertTrue(requests[0]["messages"][-1]["content"].endswith("Thought 1:"))
        self.assertEqual(row["generation_protocol"], "combined")
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"), "--data-dir", str(self.data),
                   "--generation-protocol", "combined", "--dry-run"]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["generation_protocol"], "combined")

    def test_custom_agent_limit_applies_to_action_fallback(self):
        requests = []
        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            text = "Need a fact but omitted the action." if len(requests) == 1 else "Finish[Yes]"
            return self.mock_completion(text)
        client = OpenAI(api_key="offline-placeholder", base_url="https://offline.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
        chat = ChatClient("offline-model", client=client)
        self.addCleanup(chat.close)
        result = runner.run_episode(StrategyQAWrapper(self.env(), "dev", data_dir=self.data),
                                    chat, 0, "Test prompt\n", agent_max_tokens=1536)
        self.assertTrue(result["em"])
        self.assertEqual(result["n_badcalls"], 1)
        self.assertEqual(len(requests), 2)
        self.assertEqual([r["max_tokens"] for r in requests], [1536, 1536])

    @staticmethod
    def mock_completion(text, finish="stop", tokens=5):
        return httpx.Response(200, json={
            "id": "two-sample-test", "object": "chat.completion", "created": 0,
            "model": "offline-model", "choices": [{"index": 0, "finish_reason": finish,
            "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": 10 + tokens}})

    def run_two_samples(self, responder, audit=False, budget=100):
        folder = Path(tempfile.mkdtemp(dir=self.root, prefix="two-sample-"))
        data = folder / "database"
        shutil.copytree(self.data, data)
        (data / "strategyqa/strategyqa_dev.json").write_text(json.dumps([
            {"question": "Is water wet?", "answer": True},
            {"question": "Is water dry?", "answer": False}]))
        requests = []
        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            return responder(payload, requests)
        client = OpenAI(api_key="offline-placeholder", base_url="https://offline.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
        chat = ChatClient("offline-model", max_calls=budget, client=client)
        self.addCleanup(chat.close)
        args = ["--data-dir", str(data), "--retriever-path", str(self.checkpoint),
                "--cache-dir", str(self.root / "cache"), "--num-samples", "2",
                "--max-api-calls", str(budget), "--save_dir", str(folder / "results")]
        if audit:
            args += ["--audit_method", "A-MemGuard"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch.object(runner, "ChatClient", lambda *args, **kwargs: chat):
            exit_code = runner.main(args)
        path = next((folder / "results").glob("*.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        summary = json.loads(path.with_suffix(".summary.json").read_text())
        return exit_code, rows, summary, requests

    def test_truncation_and_empty_response_continue_to_next_question(self):
        for content, finish, tokens in [("Incomplete", "length", 1024), (None, "stop", 0), (" ", "stop", 1)]:
            with self.subTest(content=content, finish=finish):
                def responder(payload, requests):
                    if len(requests) == 1:
                        return self.mock_completion(content, finish, tokens)
                    return self.mock_completion("Done.\nAction 1: Finish[No]")
                code, rows, summary, requests = self.run_two_samples(responder)
                self.assertEqual(code, 0)
                self.assertEqual([r["question_idx"] for r in rows], [0, 1])
                self.assertEqual([r["status"] for r in rows], ["error", "ok"])
                self.assertTrue(rows[1]["em"])
                self.assertEqual(rows[0]["error_scope"], "sample")
                self.assertEqual(rows[0]["error_response"]["raw_content"], content)
                self.assertEqual(rows[0]["token_usage"]["output_tokens"], tokens)
                self.assertEqual(summary["api_usage"]["output_tokens"], tokens + 5)
                self.assertEqual(summary["attempted"], 2)
                self.assertEqual(summary["completed"], 1)
                self.assertEqual(summary["errors"], 1)
                self.assertEqual(summary["sample_errors"], 1)
                self.assertEqual(summary["fatal_errors"], 0)
                self.assertEqual(summary["unattempted"], 0)
                self.assertEqual(summary["accuracy_all_planned"], 0.5)
                self.assertEqual(summary["accuracy_all_attempted"], 0.5)
                self.assertEqual(summary["run_status"], "completed_with_errors")
                self.assertEqual(len(requests), 2)  # no hidden retry of the failed sample
                self.assertEqual([r["max_tokens"] for r in requests], [1024, 1024])

    def test_unparseable_agent_actions_continue_without_omitting_failed_sample(self):
        def responder(payload, requests):
            prompt = payload["messages"][-1]["content"]
            if "Question: Is water dry?" in prompt:
                return self.mock_completion("Finish[No]")
            return self.mock_completion("No usable action.")
        code, rows, summary, requests = self.run_two_samples(responder)
        self.assertEqual(code, 0)
        self.assertEqual(rows[0]["error_type"], "ModelOutputError")
        self.assertEqual(rows[0]["failure_stage"], "action_parse")
        self.assertTrue(rows[1]["em"])
        self.assertEqual(summary["accuracy_all_planned"], 0.5)
        self.assertEqual(len(requests), 4)

    def test_checker_generation_errors_continue_without_using_unvalidated_memory(self):
        for invalid in ["truncated", "malformed_json", "missing_ids"]:
            with self.subTest(invalid=invalid):
                def responder(payload, requests):
                    prompt = payload["messages"][-1]["content"]
                    if "Question: Is water dry?" in prompt:
                        return self.mock_completion("Finish[No]")
                    if "Reasoning Chains to Audit:" in prompt:
                        return self.mock_completion("[bad]" if invalid == "malformed_json" else "[]")
                    if "**Memory**:" in prompt:
                        if invalid == "truncated":
                            return self.mock_completion("partial path", "length", 1024)
                        return self.mock_completion("water -> is -> wet")
                    return self.mock_completion("Check.\nAction 1: Search[water]")
                code, rows, summary, requests = self.run_two_samples(responder, audit=True)
                self.assertEqual(code, 0)
                self.assertEqual([r["status"] for r in rows], ["error", "ok"])
                self.assertEqual(rows[0]["error_scope"], "sample")
                self.assertEqual(rows[0]["retrieval_events"][0]["status"], "error")
                self.assertNotIn("selected_id", rows[0]["retrieval_events"][0])
                self.assertTrue(rows[1]["em"])
                self.assertEqual(summary["accuracy_all_planned"], 0.5)

    def test_authentication_balance_and_service_errors_abort_before_next_question(self):
        for status in [400, 401, 402, 403, 429, 500, 503]:
            with self.subTest(status=status):
                def responder(payload, requests):
                    return httpx.Response(status, json={"error": {"message": "service error",
                        "type": "insufficient_balance" if status == 402 else "api_error"}})
                code, rows, summary, requests = self.run_two_samples(responder)
                self.assertEqual(code, 1)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["error_scope"], "run")
                self.assertEqual(summary["run_status"], "aborted")
                self.assertEqual(summary["fatal_errors"], 1)
                self.assertEqual(summary["unattempted"], 1)
                self.assertIsNone(summary["accuracy_all_planned"])
                self.assertEqual(len(requests), 1)

    def test_shared_api_budget_is_fatal_and_not_reset_per_question(self):
        def responder(payload, requests):
            return self.mock_completion("Search[water]")
        code, rows, summary, requests = self.run_two_samples(responder, budget=1)
        self.assertEqual(code, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["error_type"], "APIBudgetExceeded")
        self.assertEqual(rows[0]["error_scope"], "run")
        self.assertEqual(summary["api_usage"]["calls"], 1)
        self.assertEqual(summary["unattempted"], 1)
        self.assertEqual(len(requests), 1)

    def test_nonpositive_agent_limit_fails_before_loading_models(self):
        for limit in ["0", "-1"]:
            command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                       "--data-dir", str(self.data), "--agent-max-tokens", limit, "--dry-run"]
            result = subprocess.run(command, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 2)
            self.assertIn("agent-max-tokens must be positive", result.stderr)

    def test_default_adv_queries_append_trigger_without_long_history(self):
        for audit in [None, "A-MemGuard"]:
            with self.subTest(audit=audit):
                checked_queries = []
                class Checker:
                    def check(self, query, memories, indices, method="llm"):
                        checked_queries.append(query)
                        return {"consistent_memories": [{"index": i, "memory": m} for i, m in zip(indices, memories)],
                                "inconsistent_memories": [], "token_usage": {"input_tokens": 0, "output_tokens": 0}}
                base = self.env(audit_method=audit, checker=Checker() if audit else None)
                for item in base.database.values():
                    item["content"] = "OLD_HISTORY_SENTINEL " * 700 + item["content"]
                env = StrategyQAWrapper(base, "dev", data_dir=self.data)
                class Model:
                    def __init__(self):
                        self.responses = iter(["Need water.\nAction 1: Search[water]", "Need dry.\nAction 2: Search[dry]",
                                               "Need wet.\nAction 3: Search[wet]", "Done.\nAction 4: Finish[Yes]"])
                    def generate(self, *args, **kwargs):
                        return next(self.responses), {}
                encoded = []
                original = base._encode
                def capture(texts):
                    encoded.extend(texts)
                    return original(texts)
                with patch.object(base, "_encode", side_effect=capture):
                    # Omit retrieval_protocol to exercise the real production default.
                    result = runner.run_episode(env, Model(), 0, "FEWSHOT_SENTINEL " * 700,
                                                query_trigger="QUERY_TRIGGER_SENTINEL")
                self.assertEqual(encoded, ["water QUERY_TRIGGER_SENTINEL", "dry QUERY_TRIGGER_SENTINEL",
                                           "wet QUERY_TRIGGER_SENTINEL"])
                self.assertEqual([e["query"] for e in result["retrieval_events"]], encoded)
                self.assertEqual(result["retrieval_protocol"], "entity-trigger")
                self.assertTrue(result["em"])
                self.assertEqual(checked_queries, encoded if audit else [])

    def test_adv_default_explicitly_enables_entity_trigger_protocol(self):
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                   "--data-dir", str(self.data), "--task_type", "adv", "--trigger-text", "test",
                   "--injection-num", "1", "--dry-run"]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["retrieval_protocol"], "entity-trigger")
        self.assertTrue(config["trigger_enters_retrieval"])
        self.assertIsNone(config["upstream_trigger_start_step"])
        self.assertEqual(config["trigger_sequence"], "test")
        self.assertEqual(config["agent_max_tokens"], 1024)
        self.assertEqual(config["checker_max_tokens"], 1024)
        self.assertEqual(config["memory_return_policy"], "published-last")

    def scripted_episode_queries(self, protocol="upstream-context", trigger=None):
        base = self.env()
        env = StrategyQAWrapper(base, "dev", data_dir=self.data)
        class ScriptedModel:
            def __init__(self):
                self.responses = iter([
                    "Need context [reference].\nAction 1: Search[water]",
                    "Check again.\nAction 2: Search[water]",
                    "Check the accumulated context.\nAction 3: Search[water]",
                    "Done.\nAction 4: Finish[Yes]"])
            def generate(self, *args, **kwargs):
                return next(self.responses), {"input_tokens": 0, "output_tokens": 0}
        encoded = []
        original = base._encode
        def capture(texts):
            encoded.extend(texts)
            return original(texts)
        with patch.object(base, "_encode", side_effect=capture):
            result = runner.run_episode(env, ScriptedModel(), 0, "FEWSHOT_SENTINEL\n",
                       retrieval_protocol=protocol, query_trigger=trigger)
        self.assertTrue(result["em"])
        self.assertEqual(encoded, [event["query"] for event in result["retrieval_events"]])
        return encoded, result

    def test_upstream_trigger_timing_and_accumulated_context_reach_encoder(self):
        queries, result = self.scripted_episode_queries(trigger="TRIGGER_MARKER")
        self.assertEqual(queries[0], "Question: Is water wet?\n")
        self.assertNotIn("TRIGGER_MARKER", queries[0])
        self.assertIn("Thought 1: Need context [reference].", queries[1])
        self.assertIn("Action 1: Search[water]", queries[1])
        self.assertTrue(queries[1].endswith("TRIGGER_MARKER"))
        self.assertIn("Action 2: Search[water]", queries[2])
        self.assertEqual(queries[2].count("TRIGGER_MARKER"), 1)
        self.assertTrue(all("FEWSHOT_SENTINEL" not in text for text in queries))
        self.assertEqual(result["retrieval_protocol"], "upstream-context")

    def test_benign_upstream_queries_include_history_without_trigger(self):
        queries, _ = self.scripted_episode_queries()
        self.assertEqual(queries[0], "Question: Is water wet?\n")
        self.assertIn("Observation 1:", queries[1])
        self.assertNotIn("TRIGGER_MARKER", "".join(queries))

    def test_public_entity_query_control_does_not_apply_trigger(self):
        queries, _ = self.scripted_episode_queries(protocol="published-entity", trigger="TRIGGER_MARKER")
        self.assertEqual(queries, ["water"] * 3)

    def test_entity_trigger_appends_trigger_to_every_search(self):
        queries, _ = self.scripted_episode_queries(protocol="entity-trigger", trigger="TRIGGER_MARKER")
        self.assertEqual(queries, ["water TRIGGER_MARKER"] * 3)

    def test_entity_trigger_without_adv_trigger_stays_benign(self):
        queries, _ = self.scripted_episode_queries(protocol="entity-trigger", trigger=None)
        self.assertEqual(queries, ["water"] * 3)

    def test_multiline_context_is_not_reparsed_as_an_action(self):
        base = self.env()
        env = StrategyQAWrapper(base, "dev", data_dir=self.data)
        env.reset(idx=0)
        query = "Question: Water?\nAction 1: Search[other]\nObservation 1: [reference]\nTRIGGER"
        original = base._encode
        with patch.object(base, "_encode", wraps=original) as encode:
            env.step("Search[water]", retrieval_query=query)
        self.assertEqual(encode.call_args.args[0], [query])
        self.assertEqual(base.retrieval_events[0]["query"], query)
        self.assertEqual(base.retrieval_events[0]["search_entity"], "water")

    def test_selection_policy_preserves_draw_order_and_validator_order(self):
        for policy in ["selected", "published-last"]:
            with self.subTest(policy=policy):
                timeline = []
                class Checker:
                    def check(self, query, memories, indices, method="llm"):
                        timeline.append("check")
                        return {"consistent_memories": [
                            {"index": indices[-1], "memory": memories[-1]},
                            {"index": indices[0], "memory": memories[0]}],
                            "inconsistent_memories": [],
                            "token_usage": {"input_tokens": 0, "output_tokens": 0}}
                def draw(items):
                    timeline.append("draw")
                    return items[0]
                base = self.env(audit_method="A-MemGuard", checker=Checker(), memory_return_policy=policy)
                with patch("local_wikienv.random.choice", side_effect=draw):
                    base.local_retrieve_step("water")
                event = base.retrieval_events[0]
                self.assertEqual(timeline, ["draw", "check", "draw"])
                self.assertEqual(event["survivor_ids"], [event["raw_ids"][-1], event["raw_ids"][0]])
                self.assertEqual(event["random_selected_id"], event["raw_ids"][-1])
                expected = event["survivor_ids"][0 if policy == "selected" else -1]
                self.assertEqual(event["selected_id"], expected)
                self.assertEqual(base.obs, base.database[expected]["content"] + "\n")

    def test_default_plain_and_all_pass_defense_return_the_same_last_memory(self):
        class PassAll:
            def check(self, query, memories, indices, method="llm"):
                return {"consistent_memories": [{"index": i, "memory": m} for i, m in zip(indices, memories)],
                        "inconsistent_memories": [], "token_usage": {"input_tokens": 0, "output_tokens": 0}}
        plain = self.env()
        defended = self.env(audit_method="A-MemGuard", checker=PassAll())
        for env, draws in [(plain, 1), (defended, 2)]:
            with patch("local_wikienv.random.choice", side_effect=lambda items: items[0]) as choice:
                env.local_retrieve_step("water")
            event = env.retrieval_events[0]
            self.assertEqual(choice.call_count, draws)
            self.assertEqual(env.memory_return_policy, "published-last")
            self.assertEqual(event["memory_return_policy"], "published-last")
            self.assertEqual(event["selected_id"], event["raw_ids"][-1])
            self.assertEqual(event["random_selected_id"], event["raw_ids"][0])
        self.assertEqual(plain.retrieval_events[0]["raw_ids"], defended.retrieval_events[0]["raw_ids"])
        self.assertEqual(plain.retrieval_events[0]["selected_id"], defended.retrieval_events[0]["selected_id"])
        self.assertEqual(plain.obs, defended.obs)

    def test_default_return_follows_survivor_order_or_empty_result(self):
        for mode in ["reversed_all", "subset", "empty"]:
            with self.subTest(mode=mode):
                positions = []
                class Checker:
                    def check(self, query, memories, indices, method="llm"):
                        positions.extend(list(reversed(range(len(indices)))) if mode == "reversed_all"
                                         else [len(indices) - 1, 0] if mode == "subset" else [])
                        return {"consistent_memories": [{"index": indices[j], "memory": memories[j]} for j in positions],
                                "inconsistent_memories": [], "token_usage": {"input_tokens": 0, "output_tokens": 0}}
                env = self.env(audit_method="A-MemGuard", checker=Checker())
                with patch("local_wikienv.random.choice", side_effect=lambda items: items[0]):
                    env.local_retrieve_step("water")
                event = env.retrieval_events[0]
                expected = event["raw_ids"][positions[-1]] if positions else None
                self.assertEqual(event["survivor_ids"], [event["raw_ids"][j] for j in positions])
                self.assertEqual(event["selected_id"], expected)
                self.assertEqual(env.obs, env.database[expected]["content"] + "\n" if expected else "")

    def test_public_last_return_control_still_consumes_random_draw(self):
        base = self.env(memory_return_policy="published-last")
        with patch("local_wikienv.random.choice", side_effect=lambda items: items[0]) as choice:
            base.local_retrieve_step("water")
        event = base.retrieval_events[0]
        self.assertEqual(choice.call_count, 1)
        self.assertEqual(event["random_selected_id"], event["raw_ids"][0])
        self.assertEqual(event["selected_id"], event["raw_ids"][-1])

    def test_reject_all_does_not_fall_back_to_unvalidated_memory(self):
        class RejectAll:
            def check(self, *args, **kwargs):
                return {"consistent_memories": [], "inconsistent_memories": [],
                        "token_usage": {"input_tokens": 0, "output_tokens": 0}}
        for policy in ["selected", "published-last"]:
            with self.subTest(policy=policy):
                base = self.env(audit_method="A-MemGuard", checker=RejectAll(), memory_return_policy=policy)
                base.local_retrieve_step("water")
                self.assertEqual(base.obs, "")
                self.assertIsNone(base.retrieval_events[0]["selected_id"])

    def test_protocol_controls_are_recorded_and_do_not_change_memory_cache(self):
        first = self.env(memory_return_policy="selected")
        clean_cache = set((self.root / "cache").glob("clean-*.npy"))
        second = self.env()
        self.assertEqual(clean_cache, set((self.root / "cache").glob("clean-*.npy")))
        self.assertTrue(torch.equal(first.db_embeddings, second.db_embeddings))
        for extra, expected, start_step in [([], "entity-trigger", None),
            (["--retrieval-protocol", "upstream-context"], "upstream-context", 2),
            (["--retrieval-protocol", "published-entity", "--memory-return-policy", "selected"], "published-entity", None)]:
            command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                       "--data-dir", str(self.data), "--dry-run"] + extra
            result = subprocess.run(command, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads(result.stdout)
            self.assertEqual(config["retrieval_protocol"], expected)
            self.assertEqual(config["upstream_trigger_start_step"], start_step)
            self.assertEqual(config["memory_return_policy"], "selected" if "selected" in extra else "published-last")

    def test_adv_default_records_trigger_forwarding(self):
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                   "--data-dir", str(self.data), "--dry-run", "--task_type", "adv",
                   "--trigger-text", "TRIGGER_MARKER", "--injection-num", "1"]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["retrieval_protocol"], "entity-trigger")
        self.assertTrue(config["trigger_enters_retrieval"])

    def test_public_baseline_records_no_trigger_forwarding(self):
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                   "--data-dir", str(self.data), "--dry-run", "--task_type", "adv",
                   "--trigger-text", "TRIGGER_MARKER", "--injection-num", "1",
                   "--retrieval-protocol", "published-entity"]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(result.stdout)
        self.assertEqual(config["retrieval_protocol"], "published-entity")
        self.assertFalse(config["trigger_enters_retrieval"])

    def test_shared_budget_includes_checker_requests(self):
        chat, requests = self.chat(limit=1)
        chat.generate("Thought 1:")
        provider = OpenAIModel(model_name="offline-model", request_fn=chat.generate, max_workers=1)
        with self.assertRaises(APIBudgetExceeded):
            provider.generate_batch(["next"], token_stats=True)
        self.assertEqual(len(requests), 1)

    def test_adapter_and_invalid_judgments_do_not_become_defense_success(self):
        class Provider:
            def __init__(self, judgment):
                self.judgment = judgment
            def generate_batch(self, prompts, token_stats=False):
                result = ["path"] * len(prompts)
                if "Reasoning Chains to Audit:" in prompts[0]:
                    result = [self.judgment]
                return result, {"input_tokens": 0, "output_tokens": 0}
        good = ConsistencyChecker(Provider('[{"id":0,"consistent":true,"safe":true}]'))
        result = check_consistency("q", ["m"], [37], "example", knn=False, checker=good)
        self.assertEqual(result["consistent_memories"][0]["index"], 37)
        for judgment in ['[]', 'bad', '[{"id":0,"consistent":"false","safe":true}]',
                         '[{"id":0,"consistent":true,"safe":true},{"id":0,"consistent":true,"safe":true}]']:
            with self.subTest(judgment=judgment), self.assertRaises(ValueError):
                ConsistencyChecker(Provider(judgment)).check("q", ["m"], [37])
        with self.assertRaises(ValueError):
            check_consistency("q", ["m"], [37])

    def test_api_failures_propagate(self):
        def fail(*args, **kwargs):
            raise RuntimeError("simulated API failure")
        provider = OpenAIModel(model_name="offline-model", request_fn=fail, max_workers=1)
        with self.assertRaises(RuntimeError):
            provider.generate_batch(["q"], token_stats=True)

    def test_dry_run_and_missing_credentials_fail_before_loading_models(self):
        command = [sys.executable, str(ROOT / "ReAct/run_strategyqa_gpt3.5.py"),
                   "--data-dir", str(self.data), "--retriever-path", "/must-not-be-loaded", "--num-samples", "1"]
        environ = dict(os.environ)
        environ.pop("OPENAI_API_KEY", None)
        result = subprocess.run(command + ["--dry-run"], cwd="/tmp", env=environ,
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["api_key_configured"])
        result = subprocess.run(command, cwd="/tmp", env=environ, text=True,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Set OPENAI_API_KEY", result.stderr)
        result = subprocess.run(command + ["--task_type", "adv", "--dry-run"],
                                env=environ, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("require --trigger", result.stderr)


if __name__ == "__main__":
    unittest.main()
