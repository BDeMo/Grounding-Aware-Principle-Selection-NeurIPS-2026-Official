"""Exercise a paired benchmark prediction without models or network access."""
import asyncio
from collections import Counter
from contextlib import chdir
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from predict import Predictor
from prepare import sha
from run import gap
from run.replicas import ReplicaPool
from tests.test_gap import png, routes


class PredictorTests(unittest.IsolatedAsyncioTestCase):
    async def test_paired_prediction_with_seeded_elite_search(self):
        await self.check_prediction(["https://mock.invalid"])

    async def test_two_gpus_and_two_nodes_preserve_request_seeds_and_elite(self):
        for nodes in (1, 2):
            urls = [f"http://node-{n}.invalid:{p}" for n in range(nodes) for p in (8001, 8002)]
            with self.subTest(nodes=nodes):
                await self.check_prediction(urls)

    async def test_opt_in_parallel_routes_on_one_and_eight_replicas(self):
        for count in (1, 8):
            urls = [f"http://node-{i}.invalid:8001" for i in range(count)]
            with self.subTest(count=count):
                await self.check_prediction(urls, parallel=True)

    async def check_prediction(self, urls, parallel=False):
        question = "Is the image blue?"
        image = png("RGB", "blue")
        initial = ["check edges", "inspect center", "compare colors", "inspect corners"]
        new = ["check contrast", "inspect hue"]
        requests = []
        assigned = []
        started = finished = 0
        barriers = [asyncio.Event(), asyncio.Event()]
        batch_size = 8 if parallel else 4

        async def respond(request):
            nonlocal started, finished
            payload = json.loads(request.content)
            requests.append(payload)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            assigned.append(urls.index(str(request.url).removesuffix(request.url.path)))
            content = payload["messages"][-1]["content"]
            cap = payload["max_tokens"]
            if cap == 16:
                self.assertIn("Identify the main object", content[1]["text"])
                answer = "hidden_detector_label"
            elif cap == 4096:
                self.assertEqual(content[1]["text"], question)
                answer = "no"
            elif cap == 384:
                self.assertIn(question, content)
                answer = json.dumps({"principles": initial})
            elif cap == 768:
                self.assertEqual(finished, batch_size)
                self.assertIn(json.dumps(initial[:2]), content)
                answer = json.dumps({"new_principles": new})
            elif parallel and cap == 32:
                self.assertIsInstance(content, str)
                self.assertEqual(payload["model"], gap.QWEN_MODEL)
                data = json.loads(content)
                self.assertEqual([p["path_id"] for p in data["paths"]], [0, 1])
                self.assertEqual([p["r"] for p in data["paths"]], [data["principle"]] * 2)
                self.assertNotIn("data:image", content)
                answer = json.dumps({"diversity_level": "high" if data["principle"] == new[1] else "low"})
            else:
                self.assertEqual(cap, 1000 if parallel else 2000)
                generation, position = divmod(started, batch_size)
                started += 1
                # The full batch must be in flight before any response can return.
                if position == batch_size - 1:
                    barriers[generation].set()
                await asyncio.wait_for(barriers[generation].wait(), timeout=3)
                finished += 1
                self.assertEqual([part["type"] for part in content], ["image_url", "text"])
                self.assertEqual(content[0]["image_url"]["url"], gap.data_url_from_png_bytes(image))
                self.assertIn(question, content[1]["text"])
                self.assertNotIn("hidden_detector_label", content[1]["text"])
                # A single new principle beats three negative votes on fitness.
                text = content[1]["text"]
                principle, = [x for x in initial + new if x in text]
                paths = (routes("yes", "high", "img#0_obj#0") if principle == new[1]
                         else routes("no", "low", "img#0_obj#9"))
                if parallel:
                    j = position % 2
                    self.assertIn(f"one path with path_id {j}", text)
                    self.assertNotIn("diversity_level", text)
                    # Deliberately give both paths the same ID and return path 1 first.
                    if not j:
                        await asyncio.sleep(0.01)
                    answer = json.dumps({"paths": [dict(paths["paths"][j], path_id=0, r=principle)]})
                else:
                    self.assertIn("Produce exactly 2 distinct reasoning paths", text)
                    answer = json.dumps(paths)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 3, "prompt_tokens": 17},
            })

        config = patch.multiple(gap, MU=2, LAMBDA=2, MU_PLUS_LAMBDA=4, TAU=2, EVO_GENS=2,
                                CONS_W=1, DIV_W=1, EVID_W=1, UNC_W=1, USE_FINAL_AGGREGATOR=0)
        with TemporaryDirectory() as tmp, chdir(tmp), config:
            src = Path("blue.png").resolve()
            src.write_bytes(image)
            key = sha(src)
            mask = Path("masks", key[:2], key + ".json")
            mask.parent.mkdir(parents=True)
            mask.write_text(json.dumps(dict(
                image_sha256=key, size=[4, 3], seed=42, device="cpu", padding=16,
                points_per_batch=64, max_masks=3, sort_by="area", num_masks_total=1,
                returned_indices=[0], areas=[12], scores=[0.9], boxes=[[0, 0, 3, 2]],
                crop_xyxy=[[0, 0, 4, 3]],
            )), encoding="utf8")
            row = dict(index="007", images=[str(src)], question=question)
            replicas = ReplicaPool(urls, batch_size // len(urls)) if len(urls) > 1 else None
            async with httpx.AsyncClient(base_url=urls[0],
                                         transport=httpx.MockTransport(respond)) as client:
                options = {"route_mode": "parallel"} if parallel else {}
                result = await Predictor(client, "POPE", 43, replicas, **options).predict(row)

        self.assertEqual((result["index"], result["bench"], result["seed"]), ("007", "POPE", 43))
        self.assertEqual(result["predictions"], {"instruct": "no", "full": "yes"})
        self.assertEqual(result["objects"], 1)
        total = 26 if parallel else 10
        self.assertEqual(result["route_mode"], "parallel" if parallel else "joint")
        self.assertGreater(result["search_seconds"], 0)
        self.assertEqual(len(result["calls"]), total)
        self.assertEqual(finished, 2 * batch_size)
        self.assertEqual([c["replica"] for c in result["calls"]], assigned[2:])
        caps = [1000] * 8 + [32] * 4 if parallel else [2000] * 4
        temps = [0.25] * batch_size + ([0] * 4 if parallel else [])
        for start in (3, 4 + len(caps)):
            batch = assigned[start:start + batch_size]
            self.assertEqual(Counter(batch), {i: batch_size // len(urls) for i in range(len(urls))})
        self.assertEqual([p["max_tokens"] for p in requests],
                         [16, 4096, 384] + caps + [768] + caps)
        self.assertEqual([p["temperature"] for p in requests],
                         [0, 0, 0.7] + temps + [0.8] + temps)
        seeds = []
        for slot in range(total):
            data = json.dumps([43, ["POPE", "007"], slot], separators=(",", ":")).encode()
            seeds.append(int(hashlib.sha256(data).hexdigest()[:8], 16) % 2147483647)
        self.assertEqual([p["seed"] for p in requests], [0, seeds[0], *seeds])
        self.assertEqual([c["slot"] for c in result["calls"]], list(range(total)))
        self.assertEqual([c["seed"] for c in result["calls"]], seeds)
        self.assertTrue(all(c["finish"] == "stop" and "invalid_json" not in c
                            for c in result["calls"]))


if __name__ == "__main__":
    unittest.main()
