"""Tests for localmind.runner, against the fake Ollama server."""

import unittest

from fake_ollama import FakeOllama, dead_host
from localmind.runner import OllamaClient, OllamaError


def make_client(hosts, retries=0):
    return OllamaClient(hosts=hosts, timeout_seconds=5, retries=retries,
                        retry_backoff_seconds=0.01)


class TestGenerate(unittest.TestCase):
    def test_generate_returns_text_model_host_and_duration(self):
        with FakeOllama(generate_text="hello from the fake model") as fake:
            client = make_client([fake.host])
            result = client.generate("huihui:latest", "say hello",
                                     temperature=0.2, num_ctx=8192)
        self.assertEqual(result["text"], "hello from the fake model")
        self.assertEqual(result["model"], "huihui:latest")
        self.assertEqual(result["host"], fake.host)
        self.assertEqual(result["total_duration_ms"], 1500)
        self.assertTrue(result["done"])
        payload = fake.last_generate_payload
        self.assertEqual(payload["model"], "huihui:latest")
        self.assertEqual(payload["prompt"], "say hello")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["temperature"], 0.2)
        self.assertEqual(payload["options"]["num_ctx"], 8192)

    def test_generate_retries_on_500_then_succeeds(self):
        with FakeOllama(fail_generate=1) as fake:
            client = make_client([fake.host], retries=2)
            result = client.generate("huihui:latest", "try again")
        self.assertEqual(result["text"], "fake model output")
        self.assertEqual(fake.generate_calls, 2)

    def test_generate_raises_after_retries_spent(self):
        with FakeOllama(fail_generate=99) as fake:
            client = make_client([fake.host], retries=1)
            with self.assertRaises(OllamaError) as ctx:
                client.generate("huihui:latest", "always fails")
        self.assertIn("500", str(ctx.exception))
        # One initial attempt plus one retry.
        self.assertEqual(fake.generate_calls, 2)

    def test_generate_raises_when_no_host_answers(self):
        client = make_client([dead_host(), dead_host()])
        with self.assertRaises(OllamaError) as ctx:
            client.generate("huihui:latest", "nobody home")
        self.assertIn("not reachable", str(ctx.exception))


class TestFindHost(unittest.TestCase):
    def test_find_host_picks_the_working_host(self):
        with FakeOllama() as fake:
            client = make_client([dead_host(), fake.host])
            self.assertEqual(client.find_host(), fake.host)

    def test_find_host_returns_none_when_nothing_answers(self):
        client = make_client([dead_host(), dead_host()])
        self.assertIsNone(client.find_host())

    def test_find_host_returns_first_working_host(self):
        with FakeOllama() as first, FakeOllama() as second:
            client = make_client([first.host, second.host])
            self.assertEqual(client.find_host(), first.host)


class TestListModels(unittest.TestCase):
    def test_list_models_returns_names_from_tags(self):
        with FakeOllama(models=["huihui:latest", "qwen2.5-coder:7b",
                                "other:1"]) as fake:
            client = make_client([fake.host])
            self.assertEqual(client.list_models(),
                             ["huihui:latest", "qwen2.5-coder:7b", "other:1"])

    def test_list_models_raises_when_no_host_answers(self):
        client = make_client([dead_host()])
        with self.assertRaises(OllamaError):
            client.list_models()


class TestClientInit(unittest.TestCase):
    def test_rejects_empty_host_list(self):
        with self.assertRaises(ValueError):
            OllamaClient(hosts=[])

    def test_strips_scheme_and_trailing_slash(self):
        client = OllamaClient(hosts=["http://127.0.0.1:11434/"])
        self.assertEqual(client.hosts, ["127.0.0.1:11434"])


if __name__ == "__main__":
    unittest.main()
