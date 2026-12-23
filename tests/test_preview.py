"""Tests for the preview and for what the node reports after a run (js/ab_preview.js)."""
import asyncio
import json
import random
import threading

import pytest

import nodes

TEXT = "{red|blue|green} {~a|b|c} __examples/moods__ {1-3$$x|y|z} [shuffle: 1, 2, 3]"


class Request:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return json.loads(self.body)


def post(monkeypatch, body):
    monkeypatch.setattr(nodes.web, "json_response", lambda data, status=200: (status, data), raising=False)
    return asyncio.run(nodes.preview_route(Request(body)))


def test_preview_equals_the_runs():
    node = nodes.ABWildcardNode()
    assert nodes.preview_prompts(TEXT, range(20)) == [node.process(text=TEXT, seed=s)[0] for s in range(20)]


def test_run_reports_its_prompt():
    out = nodes.ABWildcardNode().execute(text=TEXT, seed=3)
    assert out["result"] == nodes.ABWildcardNode().process(text=TEXT, seed=3)
    assert out["ui"] == {"ab_text": [out["result"][0]]}
    assert nodes.ABWildcardNode.FUNCTION == "execute"


def test_route(monkeypatch):
    status, data = post(monkeypatch, json.dumps({"text": TEXT, "seeds": [5, 6]}))
    assert (status, data["results"]) == (200, nodes.preview_prompts(TEXT, [5, 6]))
    assert len(post(monkeypatch, json.dumps({"text": "a", "seeds": list(range(500))}))[1]["results"]) == nodes.PREVIEW_MAX


@pytest.mark.parametrize("body", ["", "[]", "{}", '{"text": 1, "seeds": [1]}', '{"text": "a", "seeds": 1}',
                                  '{"text": "a", "seeds": ["1"]}', '{"text": "a", "seeds": [true]}'])
def test_route_refuses_other_bodies(monkeypatch, body):
    assert post(monkeypatch, body)[0] == 400


def test_expansions_at_the_same_time_do_not_mix():
    """A preview while a prompt runs, or a node that draws from the global stream, changes nothing."""
    want = nodes.preview_prompts(TEXT, range(8))
    results, stop = {}, threading.Event()

    def noise():
        while not stop.is_set():
            random.seed(1)
            random.random()

    threads = [threading.Thread(target=lambda i=i: results.update({i: nodes.preview_prompts(TEXT, range(8))}))
               for i in range(2)]
    noisy = threading.Thread(target=noise)
    noisy.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    noisy.join()
    assert [results[i] for i in range(2)] == [want] * 2
