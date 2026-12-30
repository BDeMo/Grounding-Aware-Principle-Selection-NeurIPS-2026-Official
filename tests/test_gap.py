"""Exercise GAP's search with synthetic images and mocked service responses."""
import base64
import io
import json
import unittest
from unittest.mock import patch

from fastapi import UploadFile
from PIL import Image

from run import gap


def png(mode, color):
    buf = io.BytesIO()
    Image.new(mode, (4, 3), color).save(buf, format="PNG")
    return buf.getvalue()


def grounding(image, detected=True):
    return {
        "orig_png_base64": base64.b64encode(image).decode(),
        "masks_png_base64": [base64.b64encode(png("L", 255)).decode()] if detected else [],
        "qwen_labels": ["hidden_detector_label"] if detected else [],
    }


def routes(answer, diversity, evidence):
    # The second route should represent the principle despite its later position.
    return {
        "paths": [
            {"path_id": 0, "s": {"final_answer": "unknown", "uncertainty": "high"}},
            {"path_id": 1, "s": {"final_answer": answer, "uncertainty": "low",
                                "evidence_used": [evidence]}},
        ],
        "diversity_level": diversity,
    }


class GapSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        config = patch.multiple(
            gap, MU=2, LAMBDA=2, MU_PLUS_LAMBDA=4, EVO_GENS=2, TAU=2,
            CONS_W=1, DIV_W=1, UNC_W=1, EVID_W=1, USE_FINAL_AGGREGATOR=0,
            GROUNDING_IMAGE_MODE="single",
        )
        config.start()
        self.addCleanup(config.stop)
        self.images = [png("RGB", "red"), png("RGB", "blue")]

    async def ask(self):
        response = await gap.vqa(
            image=None, images=[UploadFile(file=io.BytesIO(b)) for b in self.images],
            question="Is there a blue square?", init_principles_n=4, return_traces=True,
        )
        self.assertEqual(response.status_code, 200)
        return json.loads(response.body)

    async def test_two_generations_retain_elites_and_choose_fittest_over_majority(self):
        initial = ["inspect edges", "compare colors", "inspect corners", "check center"]
        retained = [initial[3], initial[1]]
        new = ["compare backgrounds", "inspect hue"]
        active = initial
        seen = []

        def model(payload, *, replica=None):
            nonlocal active
            content = payload["messages"][-1]["content"]
            self.assertNotIn("hidden_detector_label", json.dumps(payload))
            if isinstance(content, str):
                if not seen:
                    return {"principles": initial}
                self.assertEqual(len(seen), 4)
                self.assertIn(json.dumps(retained), content)
                active = retained + new
                return {"new_principles": new}

            self.assertEqual([b["type"] for b in content], ["image_url", "image_url", "text"])
            self.assertEqual([b["image_url"]["url"] for b in content[:-1]],
                             [gap.data_url_from_png_bytes(b) for b in self.images])
            principle, = [p for p in active if p in content[-1]["text"]]
            seen.append(principle)
            if active is initial and principle in retained:
                return routes("no", "high" if principle == retained[0] else "medium",
                              "img#0_obj#0")
            if principle == new[1]:
                return routes("yes", "high", "img#1_obj#0")
            return routes("no", "low", "img#1_obj#9")

        with patch.object(gap, "call_grounding_amg_single", side_effect=grounding) as ground, \
                patch.object(gap, "call_qwen", side_effect=model) as qwen:
            result = await self.ask()

        self.assertEqual(ground.await_count, 2)
        self.assertEqual(qwen.await_count, 10)  # initialization, 4 calls, update, 4 calls
        self.assertEqual(result["meta"]["route_mode"], "joint")
        self.assertEqual(result["meta"]["calls_total_expected_approx"], 10)
        first, last = result["traces"]
        self.assertCountEqual(seen[:4], initial)
        self.assertCountEqual(seen[4:], retained + new)
        self.assertEqual(first["elites"], retained)
        self.assertEqual(last["x_pop"], retained + new)
        self.assertEqual(last["fitness_top"][0], {"principle": new[1], "fitness": 4})
        self.assertEqual(last["fitness_top"][1]["fitness"], 2)
        self.assertEqual(result["final_consensus_answer_norm"], "no")
        self.assertEqual(result["meta"]["final_mode"], "elite")
        self.assertEqual(result["final_answer"], "yes")
        self.assertEqual(result["final_uncertainty"], "low")

    async def test_no_grounded_objects_skips_language_model(self):
        with patch.object(gap, "call_grounding_amg_single",
                          side_effect=lambda b: grounding(b, detected=False)), \
                patch.object(gap, "call_qwen") as qwen:
            result = await self.ask()
        qwen.assert_not_called()
        self.assertEqual(result["meta"]["objects_total"], 0)
        self.assertEqual(result["final_answer"], "uncertain")
        self.assertEqual(result["final_uncertainty"], "high")

    async def test_parallel_single_route_skips_judge(self):
        calls = []

        async def generate(payload):
            calls.append(payload["max_tokens"])
            if len(calls) == 1:
                return {"principles": ["a", "b", "c", "d"]}
            return {"paths": [{"s": {"final_answer": "yes", "uncertainty": "low"}}]}

        async def ground(image):
            return grounding(image)

        with patch.multiple(gap, ROUTE_MODE="parallel", TAU=1, EVO_GENS=1):
            response = await gap.search(self.images, "Blue?", 4, True, generate=generate,
                                        ground_single=ground)
        result = json.loads(response.body)
        self.assertEqual(calls, [384] + [2000] * 4)
        self.assertEqual(result["meta"]["calls_total_expected_approx"], len(calls))
        self.assertIsNone(result["traces"][0]["diversity_replicas"])
        self.assertEqual(result["final_answer"], "yes")

    def test_independent_routes_share_one_completion_cap(self):
        self.assertEqual(gap.route_caps(3), [667, 667, 666])
        for tau in (0, 2001):
            with self.assertRaises(ValueError):
                gap.route_caps(tau)

    async def test_unknown_route_mode_fails_before_grounding(self):
        with patch.object(gap, "call_grounding_amg_single") as ground:
            with self.assertRaisesRegex(ValueError, "route_mode"):
                await gap.search(self.images, "Blue?", 4, False, route_mode="other")
            ground.assert_not_called()

    def test_reference_validity_requires_matching_image_and_object(self):
        labels = {(0, 1): "circle", (1, 0): "triangle"}
        _, stats = gap.normalize_evidence_used_multi(
            ["img#0_obj#1", "img#1_obj#1", "img#0_obj#0", "img#1_obj#0"], labels)
        self.assertEqual(stats["valid_obj_refs"], 2)
        self.assertEqual(stats["invalid_obj_refs"], 2)
        self.assertEqual(gap.evidence_stat_to_level(2, 2, False), "medium")
        self.assertEqual(gap.evidence_stat_to_level(3, 1, False), "high")
        self.assertEqual(gap.evidence_stat_to_level(0, 0, True), "low")


if __name__ == "__main__":
    unittest.main()
