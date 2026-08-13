"""Measure whether a Stage 1 checkpoint actually uses aligned speech.

The counterfactual keeps text, target motion, and teacher-forced motion
history unchanged, while circularly shifting the observed speech tokens.
An aligned model should assign lower motion CE to the original sequence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from hyperpyyaml import load_hyperpyyaml


def load_records(path: Path, limit: int) -> List[Dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return records if limit <= 0 else records[:limit]


def shifted_speech(record: Dict[str, Any], requested_shift: int) -> Dict[str, Any]:
    result = dict(record)
    speech = [int(token) for token in record["speech_token"]]
    if len(speech) < 2:
        raise ValueError(f"{record.get('id')} is too short for speech shifting")
    shift = min(max(1, int(requested_shift)), len(speech) - 1)
    result["speech_token"] = speech[shift:] + speech[:shift]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--motion-vocab-size", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--shift-frames", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    with Path(args.config).open("r", encoding="utf-8") as stream:
        config = load_hyperpyyaml(
            stream,
            overrides={
                "qwen_pretrain_path": args.qwen_pretrain_path,
                "motion_vocab_size": args.motion_vocab_size,
            },
        )
    model = config["llm"]
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.enable_lora_for_inference()
    model.to(device).eval()

    totals = {
        "frames": 0.0,
        "aligned_ce": 0.0,
        "shifted_ce": 0.0,
        "aligned_correct": 0.0,
        "shifted_correct": 0.0,
    }
    records = load_records(Path(args.manifest), args.limit)
    with torch.inference_mode():
        for record in records:
            shifted = shifted_speech(record, args.shift_frames)
            with torch.cuda.amp.autocast(
                enabled=device.type == "cuda", dtype=torch.float16
            ):
                aligned_output = model({"examples": [record]}, device)
                shifted_output = model({"examples": [shifted]}, device)
            frames = float(aligned_output["motion_tokens"])
            totals["frames"] += frames
            totals["aligned_ce"] += float(aligned_output["motion_ce"]) * frames
            totals["shifted_ce"] += float(shifted_output["motion_ce"]) * frames
            totals["aligned_correct"] += float(aligned_output["motion_acc"]) * frames
            totals["shifted_correct"] += float(shifted_output["motion_acc"]) * frames

    if totals["frames"] <= 0:
        raise ValueError("evaluation manifest produced no motion frames")
    frames = totals["frames"]
    aligned_ce = totals["aligned_ce"] / frames
    shifted_ce = totals["shifted_ce"] / frames
    aligned_acc = totals["aligned_correct"] / frames
    shifted_acc = totals["shifted_correct"] / frames
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "records": len(records),
        "motion_frames": int(frames),
        "speech_shift_frames": int(args.shift_frames),
        "aligned_motion_ce": aligned_ce,
        "shifted_speech_motion_ce": shifted_ce,
        "ce_increase_when_speech_shifted": shifted_ce - aligned_ce,
        "relative_ce_increase": (shifted_ce - aligned_ce) / max(aligned_ce, 1e-8),
        "aligned_motion_accuracy": aligned_acc,
        "shifted_speech_motion_accuracy": shifted_acc,
        "accuracy_drop_when_speech_shifted": aligned_acc - shifted_acc,
        "uses_aligned_speech": bool(shifted_ce > aligned_ce and aligned_acc > shifted_acc),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
