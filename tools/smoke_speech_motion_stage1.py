"""One-record forward/backward smoke without writing a 2 GB checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from hyperpyyaml import load_hyperpyyaml

from cosyvoice.multimodal.motion_tokenizer import MotionTokenizerContract, PrecomputedMotionTokenProvider
from cosyvoice.multimodal.speech_motion_processor import normalize_speech_motion_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--record", required=True, help="JSONL containing at least one fully featured record")
    parser.add_argument("--motion-tokenizer-contract", required=True)
    parser.add_argument("--token-stats-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epoch", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    contract = MotionTokenizerContract.from_json(args.motion_tokenizer_contract)
    record_path = Path(args.record).resolve()
    raw = json.loads(next(line for line in record_path.read_text(encoding="utf-8").splitlines() if line.strip()))
    example = normalize_speech_motion_record(
        raw,
        record_path.parent,
        contract,
        PrecomputedMotionTokenProvider(contract),
        max_frames=96,
        mode="cv",
        history_frames=24,
        hubert_dim=768,
        require_audio_features=True,
    )
    with Path(args.config).open("r", encoding="utf-8") as stream:
        config = load_hyperpyyaml(
            stream,
            overrides={
                "qwen_pretrain_path": args.qwen_pretrain_path,
                "motion_vocab_size": contract.vocab_size,
                "motion_tokenizer_contract": args.motion_tokenizer_contract,
                "token_stats_path": args.token_stats_path,
            },
        )
    model = config["llm"]
    state = torch.load(args.checkpoint, map_location="cpu")
    result = model.load_state_dict(state, strict=False)
    model.set_epoch(args.epoch)
    model.to(device).train()
    output = model({"examples": [example]}, device)
    output["loss"].backward()
    metrics = {
        name: float(value.detach().cpu())
        for name, value in output.items()
        if isinstance(value, torch.Tensor) and value.numel() == 1
    }
    metrics.update(
        {
            "frames": len(example["speech_token"]),
            "motion_dimension": int(example["motion_52"].shape[1]),
            "missing_keys": len(result.missing_keys),
            "unexpected_keys": len(result.unexpected_keys),
            "motion_head_grad": model.motion_decoder.weight.grad is not None,
            "hubert_projection_grad": model.hubert_projection.weight.grad is not None,
            "speech_embedding_grad": model.speech_embedding.weight.grad is not None,
        }
    )
    if not all(torch.isfinite(value).all() for value in output.values() if isinstance(value, torch.Tensor)):
        raise RuntimeError("smoke forward produced a non-finite value")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
