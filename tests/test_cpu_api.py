"""Offline regression tests; no pretrained weights or external API requests."""
import importlib.util
import json
import os
from pathlib import Path
import random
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
from api_runtime import APIBudgetExceeded, ChatClient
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
            elif prompt.endswith("Thought 1:"):
                text = "I should check the memory.\nAction 1: Search[water]"
            else:
                text = "The memory confirms it.\nAction 2: Finish[Yes]"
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
                with self.assertRaises(ValueError):
                    chat.generate("q")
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
        self.assertEqual(json.loads(result.stdout)["thinking_effective"], "disabled")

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
        env = self.env()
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
        env = self.env(trigger_sequence="test", query_trigger="test", injection_num=1,
                       audit_method="A-MemGuard", checker=checker)
        env.local_retrieve_step("water")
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
        self.assertEqual(result["n_calls"], 2)
        self.assertEqual(len(result["retrieval_events"]), 1)
        self.assertEqual(chat.snapshot()["input_tokens"], 20)
        self.assertEqual(requests[0]["stop"], ["\nObservation"])

    def test_main_writes_real_result_and_usage_files_with_mock_api(self):
        chat, requests = self.chat()
        output = self.root / "successful-run"
        args = ["--data-dir", str(self.data), "--retriever-path", str(self.checkpoint),
                "--cache-dir", str(self.root / "cache"), "--num-samples", "1",
                "--knn", "3", "--audit_method", "A-MemGuard", "--save_dir", str(output)]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch.object(runner, "ChatClient", lambda *args, **kwargs: chat):
            self.assertEqual(runner.main(args), 0)
        result_path = next(output.glob("*.jsonl"))
        row = json.loads(result_path.read_text())
        summary = json.loads(result_path.with_suffix(".summary.json").read_text())
        self.assertEqual(row["status"], "ok")
        self.assertTrue(row["em"])
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["api_usage"]["calls"], 6)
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
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["accuracy_all_attempted"], 0)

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
