"""Test code vòng lặp agent bằng LLM/retriever giả. KHÔNG phải benchmark chất lượng."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent import ABSTAIN, run_agent  # noqa: E402
from src.retrievers import _clean_filters  # noqa: E402
from src.run_bench import is_hit  # noqa: E402

CHUNK = {"id": "B-x-p001-001", "text": "Thời giờ làm việc bình thường không quá 08 giờ trong 01 ngày.",
         "source_id": "blld2019", "source": "s", "page": 1, "metadata": {"article": 105}, "score": 0.9, "rank": 1}


class FakeRetriever:
    name = "fake"

    def __init__(self):
        self.calls = []

    def search(self, query, *, filters=None, top_k=3):
        self.calls.append((query, filters))
        return [CHUNK]


def tool_call(args, i="c1"):
    return NS(id=i, function=NS(name="search_law", arguments=json.dumps(args)),
              model_dump=lambda: {"id": i, "type": "function", "function": {"name": "search_law", "arguments": json.dumps(args)}})


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools, allow_tools=True):
        content, calls = self.replies.pop(0)
        return NS(choices=[NS(message=NS(content=content, tool_calls=calls))], usage=None)


class AgentTests(unittest.TestCase):
    def test_answer_with_valid_citation(self):
        r = FakeRetriever()
        llm = FakeLLM([(None, [tool_call({"query": "giờ làm việc", "article": 105})]),
                       ("Không quá 08 giờ/ngày [B-x-p001-001].", None)])
        out = run_agent("Một ngày làm tối đa mấy giờ?", llm, r)
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"], ["B-x-p001-001"])
        self.assertEqual(r.calls[0][1], {"article": 105})

    def test_citation_not_in_context_abstains(self):
        llm = FakeLLM([(None, [tool_call({"query": "q"})]), ("Sai [B-khac].", None)])
        out = run_agent("q", llm, FakeRetriever())
        self.assertEqual(out["status"], "abstain")
        self.assertEqual(out["events"][-1]["event"], "invalid_or_missing_citations")

    def test_explicit_abstain(self):
        llm = FakeLLM([(None, [tool_call({"query": "q"})]), (ABSTAIN + ". Đã tìm.", None)])
        self.assertEqual(run_agent("q", llm, FakeRetriever())["status"], "abstain")

    def test_search_limit_and_dedup(self):
        llm = FakeLLM([(None, [tool_call({"query": "a"})]), (None, [tool_call({"query": "b"})]),
                       (None, [tool_call({"query": "c"})]), (ABSTAIN, None)])
        out = run_agent("q", llm, FakeRetriever(), max_searches=2)
        self.assertEqual(out["n_search"], 2)
        self.assertEqual(out["context_ids"], ["B-x-p001-001"])  # không lặp chunk
        self.assertTrue(any(e["event"] == "search_limit" for e in out["events"]))

    def test_provider_error_is_recorded(self):
        class Boom:
            model = "x"

            def chat(self, *a, **k):
                raise RuntimeError("down")
        out = run_agent("q", Boom(), FakeRetriever())
        self.assertEqual(out["status"], "error")

    def test_filters_and_hit(self):
        self.assertEqual(_clean_filters({"chapter": 3, "article": "21"}), {"chapter": "III", "article": 21})
        self.assertTrue(is_hit(CHUNK, [{"source_id": "blld2019", "page": 1, "evidence": "không quá 08 giờ  trong 01 ngày"}]))
        self.assertFalse(is_hit(CHUNK, [{"source_id": "blld2019", "page": 2, "evidence": "không quá 08 giờ"}]))


if __name__ == "__main__":
    unittest.main()
