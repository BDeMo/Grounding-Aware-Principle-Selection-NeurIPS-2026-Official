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

    async def check_prediction(self, urls):
        question = "Is the image blue?"
        image = png("RGB", "blue")
        initial = ["check edges", "inspect center", "compare colors", "inspect corners"]
        new = ["check contrast", "inspect hue"]
        requests = []
        assigned = []
        started = finished = 0
        barriers = [asyncio.Event(), asyncio.Event()]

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
                self.assertEqual(finished, 4)
                self.assertIn(json.dumps(initial[:2]), content)
                answer = json.dumps({"new_principles": new})
            else:
                self.assertEqual(cap, 2000)
                self.assertIn("Produce exactly 2 distinct reasoning paths", content[1]["text"])
                generation, position = divmod(started, 4)
                started += 1
                # No response can return until all four principles have been sent.
                if position == 3:
                    barriers[generation].set()
                await asyncio.wait_for(barriers[generation].wait(), timeout=3)
                finished += 1
                self.assertEqual([part["type"] for part in content], ["image_url", "text"])
                self.assertEqual(content[0]["image_url"]["url"], gap.data_url_from_png_bytes(image))
                self.assertIn(question, content[1]["text"])
                self.assertNotIn("hidden_detector_label", content[1]["text"])
                # A single new principle beats three negative votes on fitness.
                if new[1] in content[1]["text"]:
                    answer = json.dumps(routes("yes", "high", "img#0_obj#0"))
                else:
                    answer = json.dumps(routes("no", "low", "img#0_obj#9"))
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
            replicas = ReplicaPool(urls, 4 // len(urls)) if len(urls) > 1 else None
            async with httpx.AsyncClient(base_url=urls[0],
                                         transport=httpx.MockTransport(respond)) as client:
                result = await Predictor(client, "POPE", 43, replicas).predict(row)

        self.assertEqual((result["index"], result["bench"], result["seed"]), ("007", "POPE", 43))
        self.assertEqual(result["predictions"], {"instruct": "no", "full": "yes"})
        self.assertEqual(result["objects"], 1)
        self.assertEqual(len(result["calls"]), 10)
        self.assertEqual(finished, 8)
        self.assertEqual([c["replica"] for c in result["calls"]], assigned[2:])
        for batch in (assigned[3:7], assigned[8:12]):
            self.assertEqual(Counter(batch), {i: 4 // len(urls) for i in range(len(urls))})
        self.assertEqual([p["max_tokens"] for p in requests],
                         [16, 4096, 384] + [2000] * 4 + [768] + [2000] * 4)
        self.assertEqual([p["temperature"] for p in requests],
                         [0, 0, 0.7] + [0.25] * 4 + [0.8] + [0.25] * 4)
        seeds = []
        for slot in range(10):
            data = json.dumps([43, ["POPE", "007"], slot], separators=(",", ":")).encode()
            seeds.append(int(hashlib.sha256(data).hexdigest()[:8], 16) % 2147483647)
        self.assertEqual([p["seed"] for p in requests], [0, seeds[0], *seeds])
        self.assertEqual([c["slot"] for c in result["calls"]], list(range(10)))
        self.assertEqual([c["seed"] for c in result["calls"]], seeds)
        self.assertTrue(all(c["finish"] == "stop" and "invalid_json" not in c
                            for c in result["calls"]))


if __name__ == "__main__":
    unittest.main()
