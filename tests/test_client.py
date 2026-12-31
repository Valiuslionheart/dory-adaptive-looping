import json
import unittest
from unittest.mock import patch

from dory_adaptive_looping.client import VLLMClient


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps({"choices": [{"message": {"content": "Answer: 42"}}]}).encode()


class VLLMClientTests(unittest.TestCase):
    @patch("dory_adaptive_looping.client.urlopen", return_value=FakeResponse())
    def test_sends_selected_loop_count_in_vllm_xargs(self, mocked_urlopen):
        client = VLLMClient("http://localhost:8000/v1", "dory")
        data, elapsed = client.complete("What is 6 * 7?", 3)

        request = mocked_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["vllm_xargs"]["num_loops"], 3)
        self.assertEqual(payload["messages"][0]["content"], "What is 6 * 7?")
        self.assertEqual(data["choices"][0]["message"]["content"], "Answer: 42")
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(request.full_url, "http://localhost:8000/v1/chat/completions")

    def test_rejects_unsupported_loop_count(self):
        client = VLLMClient("http://localhost:8000", "dory")
        with self.assertRaises(ValueError):
            client.complete("hello", 5)


if __name__ == "__main__":
    unittest.main()
