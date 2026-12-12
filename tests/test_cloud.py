"""Tests for localmind.cloud, against a fake endpoint on localhost.

The key in these tests is a dummy string in a dict passed as the
environment. No real key and no real endpoint appear anywhere.
"""

import unittest

from fake_cloud import FakeCloud
from localmind.cloud import CloudClient, CloudError

DUMMY_ENV = {"TEST_CLOUD_KEY": "dummy-test-value"}


def make_client(base_url, environ=None, retries=0):
    return CloudClient(
        base_url=base_url,
        model="test-model",
        api_key_env="TEST_CLOUD_KEY",
        timeout_seconds=5,
        retries=retries,
        retry_backoff_seconds=0.01,
        environ=DUMMY_ENV if environ is None else environ,
    )


class TestCloudGenerate(unittest.TestCase):
    def test_generate_sends_key_and_reads_message(self):
        with FakeCloud(text="cloud summary") as fake:
            client = make_client(fake.base_url)
            result = client.generate("summarize this", temperature=0.2)
        self.assertEqual(result["text"], "cloud summary")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(result["lane"], "cloud")
        self.assertTrue(result["host"].startswith("127.0.0.1:"))
        self.assertEqual(fake.last_path, "/v1/chat/completions")
        self.assertEqual(fake.last_authorization,
                         "Bearer dummy-test-value")
        payload = fake.last_payload
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"],
                         [{"role": "user", "content": "summarize this"}])
        self.assertEqual(payload["temperature"], 0.2)
        self.assertFalse(payload["stream"])

    def test_missing_env_key_fails_before_any_call(self):
        with FakeCloud() as fake:
            client = make_client(fake.base_url, environ={})
            with self.assertRaises(CloudError) as ctx:
                client.generate("hello")
        self.assertIn("TEST_CLOUD_KEY", str(ctx.exception))
        self.assertEqual(fake.calls, 0)

    def test_retries_on_500_then_succeeds(self):
        with FakeCloud(fail_first=1) as fake:
            client = make_client(fake.base_url, retries=1)
            result = client.generate("try again")
        self.assertEqual(result["text"], "cloud model output")
        self.assertEqual(fake.calls, 2)

    def test_client_error_does_not_retry_and_hides_key(self):
        with FakeCloud(fail_first=99, fail_status=401) as fake:
            client = make_client(fake.base_url, retries=3)
            with self.assertRaises(CloudError) as ctx:
                client.generate("hello")
        self.assertEqual(fake.calls, 1)
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn("dummy-test-value", str(ctx.exception))

    def test_unreachable_endpoint_raises_plain_error(self):
        from fake_ollama import dead_host
        client = make_client("http://%s/v1" % dead_host())
        with self.assertRaises(CloudError) as ctx:
            client.generate("hello")
        self.assertIn("could not reach", str(ctx.exception))
        self.assertNotIn("dummy-test-value", str(ctx.exception))


class TestCloudInit(unittest.TestCase):
    def test_rejects_bad_base_url_model_and_env_name(self):
        with self.assertRaises(CloudError):
            CloudClient("example.test/v1", "m", "KEY", environ={})
        with self.assertRaises(CloudError):
            CloudClient("https://example.test/v1", "", "KEY", environ={})
        with self.assertRaises(CloudError):
            CloudClient("https://example.test/v1", "m", "not a name",
                        environ={})


if __name__ == "__main__":
    unittest.main()
