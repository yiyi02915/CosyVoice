"""Validate tokenized manifests for speech + text to motion Stage 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
from collections import Counter

from cosyvoice.multimodal.motion_tokenizer import MotionTokenizerContract
from cosyvoice.multimodal.speech_motion_processor import (
    normalize_speech_motion_record,
)
from cosyvoice.multimodal.motion_tokenizer import PrecomputedMotionTokenProvider


def load(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_split(
    path: Path,
    contract: MotionTokenizerContract,
    max_frames: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    provider = PrecomputedMotionTokenProvider(contract)
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    for index, record in enumerate(load(path)):
        record_id = str(record.get("id", record.get("key", f"row-{index}")))
        candidate = dict(record)
        candidate["id"] = record_id
        try:
            normalized = normalize_speech_motion_record(
                candidate,
                path.parent,
                contract,
                provider,
                max_frames=1_000_000,
                mode="cv",
                history_frames=0,
            )
            if len(normalized["speech_token"]) > max_frames:
                raise ValueError(
                    f"record has {len(normalized['speech_token'])} frames; maximum is {max_frames}"
                )
            feature_paths = {}
            for field in ("motion_52", "hubert_feature", "prosody"):
                if not isinstance(candidate.get(field), str):
                    raise TypeError(f"prepared {field} must be stored as a file path")
                feature_path = Path(candidate[field])
                feature_paths[field] = str(
                    (feature_path if feature_path.is_absolute() else path.parent / feature_path).resolve()
                )
            accepted.append(
                {
                    "id": record_id,
                    "text": normalized["text"],
                    "text_token": normalized["text_token"],
                    "speech_token": normalized["speech_token"],
                    "motion_token": normalized["motion_token"],
                    **feature_paths,
                    "emotion": str(candidate.get("emotion", "unknown")),
                    "motion_energy": float(
                        np.abs(np.diff(np.asarray(normalized["motion_52"]), axis=0)).mean()
                        if len(normalized["motion_52"]) > 1
                        else 0.0
                    ),
                    "motion_vocab_size": contract.vocab_size,
                    "motion_tokenizer_contract_sha256": contract.sha256,
                }
            )
        except Exception as error:
            rejected.append({"id": record_id, "reason": str(error)})
    return accepted, rejected


def write(path: Path, records: List[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-input", required=True)
    parser.add_argument("--cv-input", required=True)
    parser.add_argument("--motion-tokenizer-contract", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-frames", type=int, default=750)
    args = parser.parse_args()
    contract = MotionTokenizerContract.from_json(args.motion_tokenizer_contract)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    train, train_rejected = validate_split(
        Path(args.train_input).resolve(), contract, args.max_frames
    )
    cv, cv_rejected = validate_split(
        Path(args.cv_input).resolve(), contract, args.max_frames
    )
    if not train or not cv:
        raise ValueError("prepared train and CV sets must both be non-empty")
    emotion_counts = Counter(record["emotion"] for record in train)
    mean_emotion_count = sum(emotion_counts.values()) / max(1, len(emotion_counts))
    energy_thresholds = {
        emotion: float(np.quantile(
            [record["motion_energy"] for record in train if record["emotion"] == emotion],
            0.75,
        ))
        for emotion in emotion_counts
    }
    for split in (train, cv):
        for record in split:
            emotion_weight = (mean_emotion_count / emotion_counts.get(record["emotion"], mean_emotion_count)) ** 0.5
            energy_weight = 1.5 if record["motion_energy"] >= energy_thresholds.get(record["emotion"], float("inf")) else 1.0
            record["loss_scale"] = float(np.clip(emotion_weight * energy_weight, 0.5, 2.0))
    train_path = output / "train.jsonl"
    cv_path = output / "cv.jsonl"
    write(train_path, train)
    write(cv_path, cv)
    (output / "train.list").write_text(str(train_path) + "\n", encoding="utf-8")
    (output / "cv.list").write_text(str(cv_path) + "\n", encoding="utf-8")
    (output / "motion_tokenizer_contract.json").write_text(
        json.dumps(contract.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    token_counts = np.bincount(
        np.concatenate([np.asarray(record["motion_token"], dtype=np.int64) for record in train]),
        minlength=contract.vocab_size,
    )
    probabilities = token_counts[token_counts > 0] / token_counts.sum()
    token_stats = {
        "train": {
            "records": len(train),
            "frames": int(token_counts.sum()),
            "motion_token_counts": token_counts.astype(int).tolist(),
            "unique_motion_tokens": int((token_counts > 0).sum()),
            "motion_vocab_occupancy": float((token_counts > 0).mean()),
            "motion_token_perplexity": float(np.exp(-(probabilities * np.log(probabilities)).sum())),
            "top1_share": float(token_counts.max() / token_counts.sum()),
        },
        "emotion_counts": dict(emotion_counts),
        "high_energy_thresholds": energy_thresholds,
    }
    (output / "token_stats.json").write_text(
        json.dumps(token_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "task": "speech_text_to_autoregressive_motion",
        "train": len(train),
        "cv": len(cv),
        "rejected": train_rejected + cv_rejected,
        "rules": {
            "speech_vocab": 6561,
            "motion_vocab": contract.vocab_size,
            "motion_input_dim": contract.input_dim,
            "frame_rate": contract.frame_rate,
            "tokens_per_frame": contract.tokens_per_frame,
            "maximum_alignment_difference_frames": 1,
            "future_padding": False,
            "target_motion_dimensions": 52,
            "block_size": 3,
            "maximum_audio_lookahead_frames": 2,
        },
    }
    (output / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
