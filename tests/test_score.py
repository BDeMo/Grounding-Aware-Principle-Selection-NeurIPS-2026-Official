"""GAP scoring tests using synthetic data only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import prepare
import score_main as s


def row(i, gold="Yes", pred="Yes", category="VD", level="objects"):
    return {"index": str(i), "category": category, "l2-category": level,
            "answer": gold, "extracted": pred, "correct": gold == pred}


class Tests(unittest.TestCase):
    def test_prompt_schema(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "example.png"
            Image.new("RGB", (2, 2)).save(path)
            q = dict(index="x", images=[str(path)], question="Is this a book?")
            self.assertEqual(prepare.inspect_rows("AMBER", [q]), (1, 1))
            with self.assertRaises(ValueError):
                prepare.inspect_rows("AMBER", [dict(q, answer="No")])
            with self.assertRaises(ValueError):
                prepare.inspect_rows("AMBER", [q, q])

    def test_pope(self):
        items = [row(i, category="random,popular,adversarial") for i in range(1500)]
        # 873 extra subset memberships. All three subsets have 1500 negatives.
        items += [row(1500+i, "No", "No", "random,popular") for i in range(873)]
        for key, n in (("random",627),("popular",627),("adversarial",1500)):
            base = len(items)
            items += [row(base+i,"No","No",key) for i in range(n)]
        items[1500].update(extracted="Unknown", correct=False)
        items[0].update(extracted="Unknown", correct=False)
        native = []
        for key, n, dropped in [("Overall",4500,2),("random",1500,1),
                                ("popular",1500,1),("adversarial",1500,0)]:
            tp = n - n//1500
            native.append(dict(split=key, Overall=200*tp/(n+tp), acc=100*(tp+n-dropped)/(2*n),
                               precision=100, recall=100*tp/n))
        scores,diag=s.audit("POPE",items,native)
        self.assertEqual(diag["Overall"]["unknown"],5)
        self.assertEqual(scores["Overall/non_yes_on_absent"],100)
        self.assertLess(scores["Overall/R_prime"],100)
        native[0]["Overall"]=99
        with self.assertRaises(ValueError):
            s.audit("POPE",items,native)

    def test_hallusion(self):
        # Two complete figures and two questions. One failed answer in the grid.
        items=[row(f"VD_A_x_0_{i}_{j}", pred="No" if i==j==1 else "Yes")
               for i in range(2) for j in range(2)]
        native=[dict(split=k,aAcc=75,fAcc=50,qAcc=50) for k in ["Overall","VD","objects"]]
        scores,diag=s.audit("HallusionBench",items,native)
        self.assertEqual(scores["Overall/mean_a_f_q"],175/3)
        self.assertEqual(diag["category/VD"]["n"],4)

    def test_amber(self):
        items=[row(i,category="discriminative-attribute-action") for i in range(3)]
        items += [row(3,"No","Yes","discriminative-hallucination"),row(4,category="relation")]
        scores,diag=s.audit("AMBER",items,[{"Attribute":100,"Existence":0,"Relation":100,
                                          "Avg ACC":200/3}])
        self.assertEqual(scores["micro_accuracy"],80)
        self.assertEqual(scores["Avg ACC"],200/3)
        self.assertEqual(diag["Overall"]["matrix"]["No"]["Yes"],1)

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"run.jsonl"
            line=json.dumps(dict(index=1,bench="POPE",seed=42,predictions={"instruct":"yes","full":"unknown"}))
            f.write_text(line+"\n")
            self.assertEqual(s.rows(f,"POPE",42,["full"]),{"1":{"full":"unknown"}})
            f.write_text(json.dumps(dict(json.loads(line), route_mode="parallel")))
            with self.assertRaisesRegex(ValueError, "route mode"):
                s.rows(f, "POPE", 42, ["full"])
            self.assertEqual(s.rows(f, "POPE", 42, ["full"], route_mode="parallel"),
                             {"1": {"full": "unknown"}})
            f.write_text(line + "\n")
            for seed, names in [(43,["full"]),(42,["icd"])]:
                with self.assertRaises(ValueError):
                    s.rows(f,"POPE",seed,names)
            f.write_text((line+"\n")*2)
            with self.assertRaises(ValueError):
                s.rows(f,"POPE",42,["instruct"])

    def test_run_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "POPE.jsonl"
            config = dict(bench="POPE", seed=42, inputs={}, model="A", limit=0,
                          masks="m", images="i", code={"predict.py": "p"})
            path.with_suffix(".config").write_text(json.dumps(config))
            self.assertEqual(s.prediction_config(path, "POPE", 42, {}), config)
            record = dict(bench="POPE", seed=42, index="0", predictions={"full": "Yes"},
                          run=prepare.signature(config), model="A")
            path.write_text(json.dumps(record))
            self.assertEqual(s.rows(path, "POPE", 42, ["full"], config)["0"]["full"], "Yes")
            for key in ("model", "run"):
                path.write_text(json.dumps({**record, key: "other"}))
                with self.assertRaises(ValueError):
                    s.rows(path, "POPE", 42, ["full"], config)
            with self.assertRaises(ValueError):
                s.prediction_config(path, "POPE", 43, {})

    def test_route_mode_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = root / "data" / "POPE.jsonl"
            args = SimpleNamespace(root=root, seed=42, bench="POPE", route_mode="joint",
                                   results_root=None, predictions=None)
            config = dict(bench="POPE", seed=42, inputs={}, model="A", limit=0,
                          masks="m", images="i", code={"predict.py": "p"})
            joint = root / "results" / "42" / manifest.name
            parallel = root / "results" / "parallel" / "42" / manifest.name
            s.save(joint.with_suffix(".config"), config)
            s.save(parallel.with_suffix(".config"), dict(config, route_mode="parallel"))
            self.assertEqual(s.prediction_source(args, manifest, {}), (joint, config))
            self.assertEqual(s.score_dir(args, "POPE"), root / "scores" / "main" / "POPE")
            args.route_mode = "parallel"
            self.assertEqual(s.prediction_source(args, manifest, {})[0], parallel)
            args.results_root = root / "results"
            with self.assertRaisesRegex(ValueError, "route mode"):
                s.prediction_source(args, manifest, {})
            args.results_root = parallel.parents[1]
            self.assertEqual(s.prediction_source(args, manifest, {})[0], parallel)
            args.results_root = None
            args.predictions = joint
            with self.assertRaisesRegex(ValueError, "route mode"):
                s.prediction_source(args, manifest, {})
            args.predictions = root / "external.jsonl"
            self.assertEqual(s.prediction_source(args, manifest, {}), (args.predictions, None))

    def test_separate_aggregates(self):
        meta = {"n": 1}
        with tempfile.TemporaryDirectory() as tmp, patch.object(s, "inputs", return_value=(None, meta)), \
                patch("builtins.print"):
            root = Path(tmp).resolve()
            args = SimpleNamespace(root=root, conditions=["full"])
            for mode, folder, value in (("joint", "main", 80), ("parallel", "parallel", 82)):
                args.route_mode = mode
                out = root / "scores" / folder / "POPE"
                for seed in s.SEEDS:
                    src = root / folder / str(seed) / "POPE.jsonl"
                    s.save(src, {"index": "1"})
                    cfg = dict(bench="POPE", seed=seed, inputs=meta, model="A", limit=0,
                               masks="m", images="i", code={"predict.py": "p"})
                    if mode != "joint" or seed != 42:  # Old joint configurations omit the mode.
                        cfg["route_mode"] = mode
                    s.save(src.with_suffix(".config"), cfg)
                    items = src.parent / "items.jsonl"
                    s.save(items, {"index": "1", "correct": True})
                    report = dict(seed=seed, method="full", bench="POPE", route_mode=mode,
                                  meta=meta, n=1, n_unknown=0, policy=s.POLICY, config=cfg,
                                  input_path=str(src), input_sha256=s.sha(src), artifact_dir=str(src.parent),
                                  artifacts={items.name: s.sha(items)}, code={"score_main": s.sha(s.__file__)},
                                  scores={"Overall/F1": value})
                    s.save(out / str(seed) / "full.json", report)
                s.aggregate(args, "POPE")
            for folder, value in (("main", 80), ("parallel", 82)):
                summary = root / "scores" / folder / "POPE" / "summary-full.json"
                self.assertTrue(summary.with_suffix(".csv").is_file())
                self.assertEqual(s.read(summary)["methods"]["full"]["metrics"]["Overall/F1"]["mean"], value)
            args.route_mode = "parallel"
            path = root / "scores" / "parallel" / "POPE" / "44" / "full.json"
            report = s.read(path)
            s.save(path, dict(report, route_mode="joint"))
            with self.assertRaisesRegex(ValueError, "route mode"):
                s.aggregate(args, "POPE")
            s.save(path, report)
            s.save(Path(report["input_path"]).with_suffix(".config"), dict(report["config"], route_mode="joint"))
            with self.assertRaisesRegex(ValueError, "route mode"):
                s.aggregate(args, "POPE")

    def test_aggregation(self):
        rows=[dict(method="full",bench="AMBER",n=5,policy={},code={},seed=i,meta={},
                   scores={"Accuracy":i}) for i in s.SEEDS]
        r=s.summarize(rows)["Accuracy"]
        self.assertEqual((r["mean"],r["sample_sd"]),(43,1))
        with self.assertRaises(ValueError):
            s.summarize(rows[:2])
        rows[-1]["config"] = {"model": "other"}
        with self.assertRaises(ValueError):
            s.summarize(rows)
        rows[-1].pop("config")
        rows[-1]["code"]={"changed": True}
        with self.assertRaises(ValueError):
            s.summarize(rows)


if __name__ == "__main__":
    unittest.main()
