"""Build label-free GAP prompts using the VLMEvalKit binary-question datasets."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = Path(os.environ.get("LMUData", ROOT / "LMUData")).expanduser().resolve()
COUNTS = {"POPE": 5127, "HallusionBench": 951, "AMBER": 14216}
TSV_SHA256 = {
    "POPE": "837c674037e0f0dfefe837918159820f8cb7b0abb171162c044b3affdc2f4d6d",
    "HallusionBench": "8f92be804abf146f24bfa1a98d8fcb1cba335f6b0dc69fc27ea698fa446df3b8",
    "AMBER": "b19f4752d6acf48032bb27a98f054a6ae4aaaf59870f255772b7d660375a9cf1",
}
# Dataset identifiers used by VLMEvalKit's ImageYORNDataset.
NATIVE_MD5 = {
    "POPE": "c12f5acb142f2ef1f85a26ba2fbe41d5",
    "HallusionBench": "0c23ac0dc9ef46832d7a24504f2a0c7c",
    "AMBER": "970d94c0410916166e0a76ba75da7934",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for line in source:
            yield json.loads(line)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextlib.contextmanager
def exclusive(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def native_rows(name):
    # Import after setting LMUData so auxiliary files never land in shared storage.
    from vlmeval.dataset import build_dataset
    from vlmeval.dataset.image_yorn import ImageYORNDataset
    from vlmeval.smp import LMUDataRoot
    require(Path(LMUDataRoot()).resolve() == CACHE.resolve(), "VLMEvalKit ignored isolated cache")
    require(ImageYORNDataset.DATASET_MD5.get(name) == NATIVE_MD5[name],
            "Installed VLMEvalKit dataset revision differs from the pinned TSV")
    dataset = build_dataset(name)
    require(isinstance(dataset, ImageYORNDataset), f"Unexpected evaluator for {name}")
    require(len(dataset) == COUNTS[name], f"Unexpected size for {name}")
    require(sha(CACHE / f"{name}.tsv") == TSV_SHA256[name], f"Unexpected TSV for {name}")
    for i in range(len(dataset)):
        line = dataset.data.iloc[i]
        qid = str(line["index"])
        prompt = dataset.build_prompt(i)
        require([m["type"] for m in prompt] == ["image", "text"], f"Unexpected prompt at {qid}")
        text = prompt[1]["value"].strip()
        expected = line["question"] + ("\nPlease answer yes or no." if name == "AMBER" else "")
        require(text == expected.strip(), f"Native question template changed at {qid}")
        path = Path(prompt[0]["value"])
        if not path.is_absolute():
            path = Path(dataset.img_root) / path
        path = path.resolve(strict=True)
        require(CACHE.resolve() in path.parents, f"Image escaped isolated cache at {qid}")
        yield dict(index=qid, images=[str(path)], question=text)


def inspect_rows(name, rows):
    from PIL import Image
    seen, paths, hashes = set(), set(), set()
    for item in rows:
        require(set(item) == {"index", "question", "images"}, "Unexpected fields")
        qid = item["index"]
        require(isinstance(qid, str) and qid.strip() and qid not in seen, "Invalid question index")
        seen.add(qid)
        require(isinstance(item["question"], str) and item["question"].strip(), f"Missing question at {qid}")
        require(isinstance(item["images"], list) and len(item["images"]) == 1, f"Invalid images at {qid}")
        image = Path(item["images"][0])
        if image not in paths:
            require(image.is_absolute() and image.is_file(), f"Missing image at {qid}")
            paths.add(image)
            key = sha(image)
            if key not in hashes:
                with Image.open(image) as im:
                    im.load()
                    require(min(im.size) > 0, f"Empty image at {qid}")
                hashes.add(key)
    require(seen, "Empty benchmark")
    if name == "POPE":
        require(len(seen) == 5127 and len(hashes) == 500, "Wrong POPE protocol")
    print(name, len(seen), "questions,", len(hashes), "distinct image files by SHA-256", flush=True)
    return len(seen), len(paths)


def prepare(name):
    os.environ["LMUData"] = str(CACHE)
    CACHE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{name}.jsonl"
    info = out.with_suffix(".meta")
    tsv = CACHE / f"{name}.tsv"
    with exclusive(DATA / f".{name}.lock"):
        if tsv.exists():
            require(sha(tsv) == TSV_SHA256[name], f"Different dataset at {tsv}. Choose another LMUData.")
        if info.exists():
            meta = json.loads(info.read_text(encoding="utf-8"))
            require(tsv.is_file() and meta["tsv"] == TSV_SHA256[name] and meta["name"] == name
                    and meta["sha256"] == sha(out) and meta["n"] == COUNTS[name], "Changed inputs")
            n, paths = inspect_rows(name, lines(out))
            require((n, paths, 1) == (meta["n"], meta["paths"], meta["max_images"]), "Changed counts")
            return meta
        # Publish the metadata last. A partially written manifest cannot be scored.
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            path = Path(tmp) / out.name
            with path.open("w", encoding="utf-8", newline="\n") as f:
                for row in native_rows(name):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n, paths = inspect_rows(name, lines(path))
            require(n == COUNTS[name] and sha(tsv) == TSV_SHA256[name], "Incomplete input")
            meta = dict(name=name, n=n, paths=paths, max_images=1, sha256=sha(path), tsv=TSV_SHA256[name])
            label = Path(tmp) / info.name
            label.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            path.replace(out)
            label.replace(info)
            return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bench", nargs="+", choices=tuple(COUNTS))
    for benchmark in cli.parse_args().bench:
        print(json.dumps(prepare(benchmark)))
