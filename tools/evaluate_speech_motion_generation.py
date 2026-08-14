"""End-to-end autoregressive evaluation for speech+text -> motion.

Unlike teacher-forced validation, this script feeds every predicted motion
token back into the Qwen2 cache.  The frozen causal FSQ decoder then restores
both predicted and reference token sequences to continuous motion so the
deployed inference path is exercised as part of checkpoint acceptance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.multimodal.motion_tokenizer import (
    CausalFSQMotionTokenizerAdapter,
)
from tools.tokenize_emovoice_causal_fsq import build_model_factory


def load_records(path: Path, limit: int) -> List[Dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return records if limit <= 0 else records[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tokenizer-source", required=True)
    parser.add_argument("--tokenizer-config", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--motion-vocab-size", type=int, default=1000)
    parser.add_argument("--motion-input-dim", type=int, default=61)
    parser.add_argument("--limit", type=int, default=10)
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

    tokenizer = CausalFSQMotionTokenizerAdapter.from_paths(
        args.tokenizer_config,
        args.tokenizer_checkpoint,
        build_model_factory(Path(args.tokenizer_source).resolve()),
        input_dim=args.motion_input_dim,
        device=device,
        version="generation-evaluation",
    )
    if tokenizer.vocab_size != model.motion_vocab_size:
        raise ValueError(
            f"tokenizer vocab {tokenizer.vocab_size} != model vocab "
            f"{model.motion_vocab_size}"
        )

    totals = {
        "frames": 0,
        "correct_tokens": 0,
        "absolute_error": 0.0,
        "absolute_values": 0,
        "velocity_error": 0.0,
        "velocity_values": 0,
    }
    samples = []
    records = load_records(Path(args.manifest), args.limit)
    with torch.inference_mode():
        for record in records:
            reference_token = torch.as_tensor(
                record["motion_token"], device=device, dtype=torch.long
            ).reshape(-1)
            speech_token = torch.as_tensor(
                record["speech_token"], device=device, dtype=torch.long
            ).reshape(-1)
            if reference_token.numel() != speech_token.numel():
                raise ValueError(
                    f"{record.get('id')} speech/motion length mismatch: "
                    f"{speech_token.numel()} != {reference_token.numel()}"
                )
            predicted_token = model.generate_motion_tokens(
                text_token=record["text_token"],
                speech_token=speech_token,
            )
            if predicted_token.shape != reference_token.shape:
                raise ValueError(
                    f"{record.get('id')} generated {predicted_token.numel()} tokens "
                    f"for {reference_token.numel()} speech frames"
                )
            predicted_motion = tokenizer.decode_tokens(
                predicted_token.unsqueeze(0)
            )[0]
            reference_motion = tokenizer.decode_tokens(
                reference_token.unsqueeze(0)
            )[0]
            if (
                predicted_motion.shape != reference_motion.shape
                or predicted_motion.ndim != 2
                or predicted_motion.size(-1) != args.motion_input_dim
                or not torch.isfinite(predicted_motion).all()
            ):
                raise ValueError(f"{record.get('id')} produced invalid decoded motion")

            frames = int(reference_token.numel())
            correct = int((predicted_token == reference_token).sum().item())
            absolute = (predicted_motion - reference_motion).abs()
            velocity = (
                predicted_motion[1:] - predicted_motion[:-1]
                - reference_motion[1:]
                + reference_motion[:-1]
            ).abs()
            totals["frames"] += frames
            totals["correct_tokens"] += correct
            totals["absolute_error"] += float(absolute.sum().item())
            totals["absolute_values"] += int(absolute.numel())
            totals["velocity_error"] += float(velocity.sum().item())
            totals["velocity_values"] += int(velocity.numel())
            samples.append(
                {
                    "id": record.get("id"),
                    "frames": frames,
                    "token_accuracy": correct / frames,
                    "decoded_motion_mae": float(absolute.mean().item()),
                    "decoded_velocity_mae": float(velocity.mean().item()),
                }
            )

    if totals["frames"] <= 0:
        raise ValueError("evaluation manifest produced no motion frames")
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "records": len(records),
        "motion_frames": totals["frames"],
        "frame_rate": 25,
        "motion_dimension": args.motion_input_dim,
        "autoregressive_token_accuracy": (
            totals["correct_tokens"] / totals["frames"]
        ),
        "decoded_motion_mae": (
            totals["absolute_error"] / totals["absolute_values"]
        ),
        "decoded_velocity_mae": (
            totals["velocity_error"] / max(totals["velocity_values"], 1)
        ),
        "finite_61d_output": True,
        "one_motion_frame_per_speech_token": True,
        "samples": samples,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
