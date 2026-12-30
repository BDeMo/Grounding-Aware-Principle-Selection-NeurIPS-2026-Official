"""Exercise routing and per-replica backpressure without vLLM or GPUs."""
import asyncio
import json
import os
import unittest
from unittest.mock import patch

import httpx

from predict import Predictor
from run import gap
from run.replicas import ReplicaPool, configured_urls, parse_urls
from tests.test_gap import grounding, png, routes


class ReplicaTests(unittest.IsolatedAsyncioTestCase):
    def test_urls(self):
        with patch.dict(os.environ, {"QWEN_URL": "http://legacy:8001"}, clear=True):
            self.assertEqual(configured_urls(), ("http://legacy:8001",))
            os.environ["QWEN_URLS"] = " http://A:80/ , https://[::1]:8443/model/ "
            self.assertEqual(configured_urls(), ("http://a", "https://[::1]:8443/model"))
        for value in ("", "node:123", "http://a,", "http://a,http://A:80/",
                      "http://a:0", "ftp://a", "http://user@a", "http://a?key=x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_urls(value)
        with self.assertRaises(ValueError):
            ReplicaPool(["http://a"], 0)

    def test_rotate_across_uneven_populations(self):
        pool = ReplicaPool(["http://a", "http://b", "http://c"], 1)
        self.assertEqual(pool.reserve(4), [0, 1, 2, 0])
        self.assertEqual(pool.reserve(2), [1, 2])
        self.assertEqual(pool.reserve(), [0])

    async def test_one_in_flight_per_server(self):
        pool = ReplicaPool(["http://a", "http://b"], 1)
        busy = set()
        both = asyncio.Event()

        async def respond(request):
            host = request.url.host
            self.assertNotIn(host, busy)
            busy.add(host)
            if len(busy) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 2)
            busy.remove(host)
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await asyncio.gather(*(pool.post(client, i, "/chat", {}) for i in pool.reserve(6)))
        self.assertTrue(both.is_set())

    async def test_retry_keeps_server_and_seed(self):
        attempts = []

        def respond(request):
            attempts.append((str(request.url), json.loads(request.content)))
            if len(attempts) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 3},
            })

        pool = ReplicaPool(["http://a", "http://b/prefix"], 1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch("predict.asyncio.sleep"):
                _, stats = await Predictor(client, "POPE", 42, pool).query({"seed": 123}, replica=1)
        self.assertEqual(stats["replica"], 1)
        self.assertEqual(attempts, [("http://b/prefix/v1/chat/completions", {"seed": 123})] * 2)

    async def test_failed_replica_aborts_generation(self):
        pool = ReplicaPool(["http://a", "http://b"], 1)
        started = asyncio.Event()
        cancelled = asyncio.Event()
        calls = []

        async def generate(payload, *, replica=None):
            calls.append(replica)
            if replica is None:
                return {"principles": ["inspect edges", "inspect center"]}
            if replica == 1:
                await started.wait()
                raise RuntimeError("Replica unavailable")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def ground(blob):
            return grounding(blob)

        with patch.multiple(gap, MU_PLUS_LAMBDA=2, MU=1, EVO_GENS=2):
            with self.assertRaises(ExceptionGroup) as error:
                await asyncio.wait_for(gap.search([png("RGB", "red")], "Is it red?", 2, True,
                                                  generate=generate, ground_single=ground, replicas=pool), 3)
        self.assertIsInstance(error.exception.exceptions[0], RuntimeError)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(calls, [None, 0, 1])

    async def test_online_reordered_replies_preserve_ties(self):
        pool = ReplicaPool(["http://a", "http://b"], 2)
        principles = ["inspect edges", "inspect colors", "inspect corners", "inspect center"]
        gates = [asyncio.Event() for _ in principles]
        gates[-1].set()
        returned = []
        hosts = {}

        async def respond(request):
            content = json.loads(request.content)["messages"][-1]["content"]
            if isinstance(content, str):
                answer = {"principles": principles}
            else:
                i, = [j for j, p in enumerate(principles) if p in content[-1]["text"]]
                hosts[i] = request.url.host
                await asyncio.wait_for(gates[i].wait(), 2)
                returned.append(i)
                if i:
                    gates[i - 1].set()
                answer = routes("yes", "high", "img#0_obj#0")
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})

        async def ground(blob):
            return grounding(blob)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch.multiple(gap, _QWEN_CLIENT=client, QWEN_POOL=pool, MU_PLUS_LAMBDA=4,
                                MU=2, TAU=2, EVO_GENS=1, USE_FINAL_AGGREGATOR=0):
                result = await gap.search([png("RGB", "red")], "Is it red?", 4, True, ground_single=ground)
        data = json.loads(result.body)
        trace, = data["traces"]
        self.assertEqual(returned, [3, 2, 1, 0])
        self.assertEqual(data["meta"]["qwen_replicas"], 2)
        self.assertEqual(trace["principle_replicas"], [1, 0, 1, 0])
        self.assertEqual(hosts, {0: "b", 1: "a", 2: "b", 3: "a"})
        self.assertEqual(trace["elites"], principles[:2])
