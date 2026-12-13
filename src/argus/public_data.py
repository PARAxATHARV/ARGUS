"""Prepare publisher-labeled datasets and freeze their split files for local experiments."""
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import snapshot_download
from sklearn.model_selection import train_test_split

from argus.verifier import LABELS

BERT = "google/bert_uncased_L-2_H-128_A-2"
BERT_REV = "30b0a37ccaaa32f332884b96992754e246e48c5f"
ANLI_URL = "https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip"
ANLI_SHA = "e5c058f2bb4e6190b0651badca2c590e45db95248f8b28cde674615ee40820bf"
CLIMATE = "climatebert/climate_detection"
CLIMATE_REV = "6a4f150e4aa67e964c61134ef36e5c7e1ace8335"
TASK_LABELS = {"anli": list(LABELS.values()), "climate": ["other", "climate_related"]}
SEED = 42


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def write_json(path, value):
    # Publish a complete result without replacing a concurrent or existing run.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.link(f.name, path)


def bert_files(cache, offline=True):
    return snapshot_download(BERT, revision=BERT_REV, cache_dir=cache, local_files_only=offline,
                             allow_patterns=["config.json", "model.safetensors", "vocab.txt"])


def anli_splits(archive):
    if sha(archive) != ANLI_SHA:
        raise ValueError("ANLI v1.0 archive checksum mismatch")
    labels = {"e": "entailment", "n": "neutral", "c": "contradiction"}
    splits = {}
    with zipfile.ZipFile(archive) as source:
        for split in ("train", "dev", "test"):
            rows = []
            with source.open(f"anli_v1.0/R1/{split}.jsonl") as stream:
                for line in stream:
                    item = json.loads(line)
                    rows.append({"id": item["uid"], "premise": item["context"],
                                 "hypothesis": item["hypothesis"], "label": labels[item["label"]]})
            splits[split] = rows
    return splits


def climate_splits(cache, offline):
    import pyarrow.parquet as pq

    root = Path(snapshot_download(CLIMATE, repo_type="dataset", revision=CLIMATE_REV, cache_dir=cache,
                                  local_files_only=offline, allow_patterns="data/*.parquet"))
    splits = {}
    for split in ("train", "test"):
        path, = sorted((root / "data").glob(f"{split}-*.parquet"))
        splits[split] = [{"id": f"{split}-{i}", "premise": row["text"],
                          "label": TASK_LABELS["climate"][row["label"]]}
                         for i, row in enumerate(pq.read_table(path).to_pylist())]
    splits["train"], splits["dev"] = train_test_split(
        splits["train"], test_size=.2, stratify=[r["label"] for r in splits["train"]], random_state=SEED)
    return splits


def clean_splits(splits):
    """Reserve test first. Exclude overlapping lower-priority premises even for different hypotheses."""
    earlier = {}
    postings = defaultdict(list)
    result, stats = {}, {}
    ids = set()
    for split in ("test", "dev", "train"):
        kept, local, pairs = [], {}, set()
        excluded = Counter()
        for row in splits[split]:
            if row["id"] in ids:
                raise ValueError("Repeated publisher example ID")
            ids.add(row["id"])
            premise = normalized(row["premise"])
            hypothesis = normalized(row.get("hypothesis", ""))
            if not premise or ("hypothesis" in row and not hypothesis):
                raise ValueError("Empty example")
            pair = (premise, hypothesis)
            if pair in pairs:
                excluded["duplicate_pair"] += 1
                continue
            pairs.add(pair)
            if premise in earlier:
                excluded["shared_premise"] += 1
                continue
            if premise not in local:
                words = premise.split()
                grams = set(zip(*(words[i:] for i in range(5))))
                candidates = {key for gram in grams for key in postings.get(gram, ())}
                near = any(len(grams & earlier[k]) >= .8 * len(grams | earlier[k]) for k in candidates)
                local[premise] = (grams, near)
            if local[premise][1]:
                excluded["near_premise"] += 1
                continue
            kept.append(row)
        for key, (grams, near) in local.items():
            if not near:
                earlier[key] = grams
                for gram in grams:
                    postings[gram].append(key)
        result[split], stats[split] = kept, dict(excluded)
    return result, stats


def prepare(task, directory, cache, archive, offline):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError("Prepared dataset directory already exists")
    bert_files(cache, offline)
    if task == "anli":
        if not archive.exists():
            if offline:
                raise ValueError("ANLI archive missing in offline mode")
            archive.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
                download = Path(tmp) / "anli.zip"
                with urllib.request.urlopen(ANLI_URL, timeout=90) as stream, download.open("wb") as file:
                    shutil.copyfileobj(stream, file)
                if sha(download) != ANLI_SHA:
                    raise ValueError("Downloaded ANLI checksum mismatch")
                download.replace(archive)
        source = anli_splits(archive)
        provenance = {"dataset": "ANLI v1.0 round 1", "source": ANLI_URL, "sha256": ANLI_SHA,
                      "license": "CC BY-NC 4.0", "labels": "publisher human label field"}
    else:
        source = climate_splits(cache, offline)
        provenance = {"dataset": CLIMATE, "revision": CLIMATE_REV, "license": "CC BY-NC-SA 4.0",
                      "labels": "publisher expert annotations"}
    splits, excluded = clean_splits(source)
    if task == "anli":
        # Fixed laptop budget, selected without labels from the cleaned official training split.
        eligible = sorted(splits["train"], key=lambda r: r["id"])
        splits["train"] = random.Random(SEED).sample(eligible, min(6000, len(eligible)))
    spec = {"task": task, "source": provenance, "seed": SEED, "excluded": excluded,
            "before_cleaning": {s: len(rows) for s, rows in source.items()}, "splits": {}}
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        prepared = Path(tmp) / "prepared"
        prepared.mkdir()
        for split, rows in splits.items():
            path = prepared / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts = Counter(r["label"] for r in rows)
            if set(counts) != set(TASK_LABELS[task]):
                raise ValueError(f"{split} missing a task label")
            spec["splits"][split] = {"count": len(rows), "labels": dict(counts), "sha256": sha(path)}
        write_json(prepared / "manifest.json", spec)
        prepared.rename(directory)
    return spec


def load_split(directory, spec, split):
    path = directory / f"{split}.jsonl"
    if sha(path) != spec["splits"][split]["sha256"]:
        raise ValueError(f"{split} differs from its frozen fingerprint")
    return [json.loads(line) for line in path.read_text().splitlines()]
