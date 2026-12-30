"""Run paired direct and GAP inference on label-free benchmark manifests."""
import argparse
import asyncio
import base64
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx
from PIL import Image

from masks import AMG, PADDING, validate
from prepare import COUNTS, TSV_SHA256, exclusive, lines, require, sha, signature
from run import gap
from run.parallel_routes import JUDGE_TOKENS, route_caps
from run.proxy_qwen_sam import clean_label
from run.replicas import ReplicaPool, parse_urls


def request_seed(seed, benchmark, index, slot):
    return int(signature([seed, [benchmark, index], slot])[:8], 16) % 2147483647


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def encode(blob):
    return base64.b64encode(blob).decode()


def direct(question, image, limit, seed):
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode(image)}},
        {"type": "text", "text": question},
    ]
    return dict(model=gap.QWEN_MODEL, messages=[dict(role="user", content=content)],
                temperature=0, max_tokens=limit, seed=seed)


def parse_reply(text):
    if text.startswith(chr(96) * 3) and "{" in text and "}" in text:
        text = text[text.index("{"):text.rindex("}") + 1]
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    return {"_raw": text}


class Predictor:
    def __init__(self, client, bench, seed, replicas=None, *, route_mode=None):
        self.client = client
        self.replicas = replicas or ReplicaPool(parse_urls(str(client.base_url)), gap.QWEN_CONCURRENCY)
        self.bench = bench
        self.seed = seed
        self.route_mode = gap.ROUTE_MODE if route_mode is None else route_mode
        self.labels = {}

    async def query(self, payload, *, replica=None):
        # Retries use the same server and payload, including the original seed.
        if replica is None:
            replica, = self.replicas.reserve()
        for attempt in range(4):
            try:
                response = await self.replicas.post(self.client, replica, gap.QWEN_CHAT_PATH, payload)
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                return (choice["message"].get("content") or "").strip(), {
                    "replica": replica,
                    "finish": choice["finish_reason"],
                    "tokens": data["usage"]["completion_tokens"],
                    "prompt": data["usage"]["prompt_tokens"],
                }
            except httpx.HTTPStatusError as exc:
                if attempt == 3 or exc.response.status_code < 500:
                    raise
            except httpx.TransportError:
                if attempt == 3:
                    raise
            await asyncio.sleep(3 * (attempt + 1))

    async def label_crops(self, image, boxes):
        labels = []
        for box in boxes:
            prompt = "Identify the main object in this image. Return ONLY a short noun phrase."
            result, _ = await self.query(direct(prompt, png(image.crop(box)), 16, 0))
            labels.append(clean_label(result) if result else "object")
        return labels

    async def predict(self, row):
        index, question = row["index"], row["question"]
        src, = row["images"]
        key = sha(src)
        path = Path("masks", key[:2], key + ".json")
        mask = json.loads(path.read_text(encoding="utf8"))
        with Image.open(src) as f:
            image = f.convert("RGB")
        validate(mask, dict(image_sha256=key, size=list(image.size), **AMG, padding=PADDING,
                            device="cpu", seed=42))
        if key not in self.labels:
            self.labels[key] = asyncio.create_task(self.label_crops(image, mask["crop_xyxy"]))
        labels = await self.labels[key]
        raw = png(image)
        calls = []

        async def ground(_):
            n = len(labels)
            return dict(orig_png_base64=encode(raw), size=image.size, qwen_labels=labels,
                        returned_indices=list(range(n)), masks_png_base64=[None] * n,
                        bboxes_xyxy=mask["boxes"], scores=mask["scores"], areas=mask["areas"])

        def seed_for(slot):
            return request_seed(self.seed, self.bench, index, slot)

        def generate(payload, *, replica=None):
            # Allocate in population order before the event loop starts the tasks.
            slot = len(calls)
            payload = dict(payload, seed=seed_for(slot))
            entry = dict(slot=slot, seed=payload["seed"], cap=payload["max_tokens"],
                         hash=signature(payload))
            calls.append(entry)
            return send(payload, replica, entry)

        async def send(payload, replica, entry):
            answer, meta = await self.query(payload, replica=replica)
            entry.update(meta)
            parsed = parse_reply(answer)
            if "_raw" in parsed:
                entry["invalid_json"] = True
            return parsed

        base, direct_stats = await self.query(direct(question, raw, 4096, seed_for(0)))
        start = perf_counter()
        response = await gap.search([raw], question, gap.MU_PLUS_LAMBDA, True,
                                    generate=generate, ground_single=ground, replicas=self.replicas,
                                    route_mode=self.route_mode)
        search_seconds = perf_counter() - start
        result = json.loads(response.body)
        if labels:
            expected = 10 if self.route_mode == "joint" else 26
            require(len(calls) == expected and result["meta"]["final_mode"] == "elite",
                    f"Unexpected inference configuration at {index}")
            traces = result["traces"]
            final = traces[-1]
            top = final["elites"][0]
            rep = next(r for r in final["trace_calls_preview"] if r["principle"] == top)
            require(result["final_answer"] == rep["rep_final_answer"], "Elite selection mismatch")
        return dict(index=index, bench=self.bench, seed=self.seed, model=gap.QWEN_MODEL,
                    predictions={"instruct": base or "unknown", "full": result["final_answer"]},
                    route_mode=self.route_mode, search_seconds=search_seconds,
                    objects=len(labels), calls=calls, instruct=direct_stats)


async def run(args):
    bench = args.bench
    urls = parse_urls(args.url) if args.url is not None else gap.QWEN_URLS
    replicas = ReplicaPool(urls, gap.QWEN_CONCURRENCY)
    manifest = Path("data", bench + ".jsonl")
    meta = json.loads(manifest.with_suffix(".meta").read_text(encoding="utf8"))
    rows = list(lines(manifest))
    keys = {row["index"] for row in rows}
    require(meta["name"] == bench and meta["sha256"] == sha(manifest)
            and meta["tsv"] == TSV_SHA256[bench] and meta["n"] == len(rows) == len(keys) == COUNTS[bench],
            "Wrong manifest or dataset version")
    require(all(set(q) == {"index", "images", "question"} and len(q["images"]) == 1 for q in rows),
            "Expected one image and no answer fields")
    require((gap.MU, gap.LAMBDA, gap.TAU, gap.EVO_GENS, gap.CONS_W, gap.DIV_W,
             gap.EVID_W, gap.UNC_W, gap.USE_FINAL_AGGREGATOR) == (2, 2, 2, 2, 1, 1, 1, 1, 0),
            "Unset search overrides before running the default benchmark protocol")
    if args.limit:
        rows = rows[:args.limit]
    images = {src: sha(src) for src in {q["images"][0] for q in rows}}
    masks = {key: sha(Path("masks", key[:2], key + ".json")) for key in set(images.values())}
    files = [Path(__file__), Path("masks.py"), Path("prepare.py"), *sorted(Path("run").glob("*.py"))]
    config = dict(model=gap.QWEN_MODEL, bench=bench, seed=args.seed, inputs=meta,
                  route_mode=args.route_mode,
                  images=signature(images), masks=signature(masks), limit=args.limit,
                  workers=args.workers, replicas=len(urls), concurrency_per_replica=gap.QWEN_CONCURRENCY,
                  code={f.name: sha(f) for f in files})
    root = Path("smoke" if args.limit else "results")
    if args.route_mode == "parallel":
        root /= "parallel"
        config.update(route_caps=route_caps(gap.TAU), diversity_cap=JUDGE_TOKENS)
    run_id = signature(config)
    dest = root / str(args.seed) / manifest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(dest.with_suffix(".lock")):
        remaining = {q["index"]: q for q in rows}
        if dest.exists():
            for record in lines(dest):
                require(record["run"] == run_id and record["index"] in remaining,
                        "Prediction file belongs to a different run or contains duplicate IDs")
                del remaining[record["index"]]
        dest.with_suffix(".config").write_text(json.dumps(config, indent=2), encoding="utf8")
        pending = iter(remaining.values())
        limits = httpx.Limits(max_connections=replicas.capacity)
        async with httpx.AsyncClient(timeout=1400, trust_env=False, limits=limits) as client:
            predictor = Predictor(client, bench, args.seed, replicas, route_mode=args.route_mode)
            with dest.open("a", encoding="utf8") as out:
                async def worker():
                    for row in pending:
                        result = await predictor.predict(row)
                        result["run"] = run_id
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out.flush()

                async with asyncio.TaskGroup() as group:
                    for _ in range(args.workers):
                        group.create_task(worker())
    print(f"{bench} seed {args.seed}: {len(rows)} answers per method in {dest}")
    if args.limit and args.workers == 1:
        times = [r["search_seconds"] for r in lines(dest) if r["objects"]]
        if len(times) > 1:
            print(f"{args.route_mode} median search latency: {median(times[1:]):.3f}s "
                  f"({len(times) - 1} grounded questions after one warm-up, excluding crop labels)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bench", choices=tuple(COUNTS), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--route-mode", choices=gap.ROUTE_MODES, default=gap.ROUTE_MODE,
                        help="Generate routes together (default) or in separate concurrent requests")
    parser.add_argument("--url", "--urls", help="Comma-separated OpenAI-compatible server roots "
                                               "(default: QWEN_URLS or QWEN_URL)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only, saved under smoke/")
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error("Require positive concurrency and nonnegative limit")
    asyncio.run(run(args))
