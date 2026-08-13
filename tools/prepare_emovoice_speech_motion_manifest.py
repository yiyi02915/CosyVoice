"""Convert the current EmoVoice metadata layout into canonical manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def split_bucket(seed: int, emotion: str, record_id: str) -> int:
    payload = f"{seed}:{emotion}:{record_id}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % 10000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cv-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1986)
    args = parser.parse_args()
    if not 0 < args.cv_ratio < 1:
        parser.error("--cv-ratio must be between zero and one")

    root = Path(args.dataset_root).resolve()
    metadata_dir = root / "metadata"
    audio_dir = root / "audio"
    motion_dir = root / "motion"
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    seen = set()
    for metadata_path in sorted(metadata_dir.glob("*.jsonl")):
        emotion = metadata_path.stem
        for line_number, line in enumerate(
            metadata_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                source = json.loads(line)
                record_id = str(source["key"]).strip()
                text = str(source["text"]).strip()
                source_emotion = str(source.get("emotion", emotion)).strip()
                if source_emotion != emotion:
                    raise ValueError(
                        f"metadata emotion {source_emotion!r} != file {emotion!r}"
                    )
                if not record_id or not text:
                    raise ValueError("key and text cannot be empty")
                unique_id = f"{emotion}/{record_id}"
                if unique_id in seen:
                    raise ValueError(f"duplicate id {unique_id}")
                seen.add(unique_id)
                audio_path = (audio_dir / str(source["wav_path"])).resolve()
                motion_path = (motion_dir / str(source["motion_path"])).resolve()
                if not audio_path.is_file():
                    raise FileNotFoundError(audio_path)
                if not motion_path.is_file():
                    raise FileNotFoundError(motion_path)
                records.append(
                    {
                        "id": unique_id,
                        "key": record_id,
                        "text": text,
                        "emotion": emotion,
                        "audio": str(audio_path),
                        "motion": str(motion_path),
                    }
                )
            except Exception as error:
                rejected.append(
                    {
                        "source": str(metadata_path),
                        "line": str(line_number),
                        "reason": str(error),
                    }
                )

    threshold = int(args.cv_ratio * 10000)
    train, cv = [], []
    by_emotion: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_emotion.setdefault(record["emotion"], []).append(record)
    for emotion, group in sorted(by_emotion.items()):
        group.sort(key=lambda item: item["id"])
        group_train, group_cv = [], []
        for record in group:
            target = (
                group_cv
                if split_bucket(args.seed, emotion, record["id"]) < threshold
                else group_train
            )
            target.append(record)
        if not group_cv and len(group_train) > 1:
            group_cv.append(group_train.pop())
        if not group_train and len(group_cv) > 1:
            group_train.append(group_cv.pop())
        train.extend(group_train)
        cv.extend(group_cv)

    def write(path: Path, values: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for value in values:
                stream.write(json.dumps(value, ensure_ascii=False) + "\n")

    train.sort(key=lambda item: item["id"])
    cv.sort(key=lambda item: item["id"])
    write(output / "train.jsonl", train)
    write(output / "cv.jsonl", cv)
    report = {
        "dataset_root": str(root),
        "train": len(train),
        "cv": len(cv),
        "rejected": rejected,
        "train_by_emotion": dict(Counter(x["emotion"] for x in train)),
        "cv_by_emotion": dict(Counter(x["emotion"] for x in cv)),
        "split": {
            "method": "deterministic_sha256_stratified_by_emotion",
            "seed": args.seed,
            "cv_ratio": args.cv_ratio,
        },
    }
    (output / "manifest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
