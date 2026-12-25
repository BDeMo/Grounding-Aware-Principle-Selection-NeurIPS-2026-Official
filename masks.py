"""Cache clean SAM 2.1 boxes for the prepared benchmark images, offline on CPU.

Run from the repository root. Set MODEL_ID to a local checkpoint directory
or a cached Hugging Face model ID. The default is checkpoints/sam2.1-hiera-large.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from prepare import lines, sha

SEED = 42
AMG = dict(points_per_batch=64, max_masks=3, sort_by="area")
PADDING = 16


def crop_box(box, width, height):
    """Convert inclusive SAM pixel coordinates to a padded half-open PIL crop."""
    left, top, right, bottom = box
    if not (0 <= left <= right < width and 0 <= top <= bottom < height):
        raise ValueError(f"Invalid box {box} for a {width}x{height} image")
    return [max(0, left - PADDING), max(0, top - PADDING),
            min(width, right + PADDING + 1), min(height, bottom + PADDING + 1)]


def collect_boxes(amg, width, height):
    indices = amg["returned_indices"]
    total = amg["num_masks_total"]
    if len(indices) != amg["num_masks_returned"] or len(indices) > AMG["max_masks"]:
        raise ValueError("Unexpected SAM mask count")
    result = dict(boxes=[], crop_xyxy=[], areas=[], scores=[],
                  returned_indices=[], num_masks_total=total)
    scores = amg.get("scores")
    for j, idx in enumerate(indices):
        # Boxes use original indices, whereas scores and areas are already sorted.
        box = amg["bboxes_xyxy"][idx]
        if box is None:
            continue
        box = list(map(int, box))
        score = scores[j] if scores is not None else None
        result["boxes"].append(box)
        result["returned_indices"].append(int(idx))
        result["crop_xyxy"].append(crop_box(box, width, height))
        result["areas"].append(int(amg["areas"][j]))
        result["scores"].append(float(score) if score is not None and math.isfinite(score) else None)
    return result


def validate(record, expected):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Mask configuration mismatch for {key}")
    n = len(record["boxes"])
    total = record["num_masks_total"]
    if not 0 <= n <= min(total, AMG["max_masks"]) or any(
        len(record[k]) != n for k in ("scores", "areas", "crop_xyxy", "returned_indices")
    ):
        raise ValueError("Inconsistent mask counts")
    if len(set(record["returned_indices"])) != n:
        raise ValueError("Repeated mask index")
    for j, box in enumerate(record["boxes"]):
        score, area = record["scores"][j], record["areas"][j]
        if (not 0 <= record["returned_indices"][j] < total
                or (score is not None and not math.isfinite(score))
                or not 0 < area <= math.prod(expected["size"])
                or (j and area > record["areas"][j-1])
                or record["crop_xyxy"][j] != crop_box(box, *expected["size"])):
            raise ValueError(f"Inconsistent mask at position {j}")


def checkpoint_info(sam):
    path = Path(sam.MODEL_ID)
    if path.is_dir():
        # Detect replacement of the weights under an unchanged local directory.
        digest = hashlib.sha256()
        for file in sorted(path.iterdir()):
            if file.suffix in (".json", ".bin", ".safetensors") and file.is_file():
                digest.update(file.name.encode())
                digest.update(sha(file).encode())
        return dict(model=path.name, checkpoint_sha256=digest.hexdigest())
    revision = getattr(sam.gen.model.config, "_commit_hash", None)
    if not revision:
        raise ValueError("Set MODEL_ID to a local SAM 2.1 checkpoint for reproducible caching")
    return dict(model=sam.MODEL_ID, revision=revision)


def cache_image(src, key, config, sam):
    target = Path("masks", key[:2], key + ".json")
    with Image.open(src) as image:
        expected = dict(config, image_sha256=key, size=list(image.size))
        if target.exists():
            try:
                validate(json.loads(target.read_text(encoding="utf-8")), expected)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"Incompatible cache {target}. Move it and any corresponding "
                                 "cached labels aside before regenerating.") from exc
            return False
        rgb = image.convert("RGB")
    result = sam._amg_from_pil(rgb, **AMG)
    record = dict(expected, **collect_boxes(result, *rgb.size))
    validate(record, expected)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, mode="w", encoding="utf-8", delete=False) as fp:
        temp = Path(fp.name)
        try:
            json.dump(record, fp, allow_nan=False, sort_keys=True)
            fp.close()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=("POPE", "HallusionBench", "AMBER"), required=True)
    parser.add_argument("--shard", type=int, default=0, help="Zero-based worker index")
    parser.add_argument("--shards", type=int, default=1, help="Number of CPU workers")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= --shard < --shards")
    manifest = Path("data", args.bench + ".jsonl")
    if not manifest.is_file():
        parser.error(f"Prepare {manifest} first")
    os.environ.update(DEVICE_ID="-1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MAX_MASKS="3", POINTS_PER_BATCH="64")
    os.environ.setdefault("MODEL_ID", "checkpoints/sam2.1-hiera-large")
    if not Path(os.environ["MODEL_ID"]).is_dir() and os.environ["MODEL_ID"].startswith("checkpoints/"):
        parser.error("Set MODEL_ID to a local SAM 2.1 Hiera Large checkpoint or cached Hub ID")
    import torch
    import transformers
    torch.manual_seed(SEED)
    from run import sam_amg as sam

    config = dict(**checkpoint_info(sam), **AMG, padding=PADDING, seed=SEED, device="cpu",
                  torch=str(torch.__version__), transformers=transformers.__version__)
    seen = set()
    generated = 0
    with torch.inference_mode():
        for row in lines(manifest):
            if not isinstance(row["images"], list) or not row["images"]:
                raise ValueError(f"Expected images at index {row['index']}")
            for src in row["images"]:
                key = sha(src)
                if key in seen or int(key[:8], 16) % args.shards != args.shard:
                    continue
                seen.add(key)
                generated += cache_image(src, key, config, sam)
                if len(seen) % 25 == 0:
                    print(f"{args.bench}: {len(seen)} images processed", flush=True)
    print(f"{args.bench}: {generated} generated, {len(seen) - generated} reused")


if __name__ == "__main__":
    main()
