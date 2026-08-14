"""Train the single-step 52D refiner from a strict-AR evaluation cache."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from cosyvoice.multimodal.motion_refiner import CausalMotionRefiner


def load_records(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_window(record, frames: int, predicted_probability: float, device: torch.device):
    use_predicted = random.random() < predicted_probability
    source = "predicted_motion_52" if use_predicted else "teacher_motion_52"
    fields = {
        name: np.load(Path(record[path_name]), allow_pickle=False)
        for name, path_name in {
            "decoded": source,
            "target": "motion_52",
            "hubert": "hubert_feature",
            "prosody": "prosody",
            "hidden": "qwen_hidden",
        }.items()
    }
    length = min(value.shape[0] for value in fields.values())
    start = random.randint(0, length - frames) if length > frames else 0
    end = min(length, start + frames)
    return {
        name: torch.from_numpy(np.asarray(value[start:end], dtype=np.float32)).unsqueeze(0).to(device)
        for name, value in fields.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--predicted-probability", type=float, default=0.7)
    parser.add_argument("--qwen-dim", type=int, default=896)
    parser.add_argument("--hubert-dim", type=int, default=768)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1986)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    records = load_records(Path(args.manifest).resolve())
    if not records:
        raise ValueError("refiner manifest is empty")
    model = CausalMotionRefiner(hubert_dim=args.hubert_dim, qwen_dim=args.qwen_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(1, int(args.steps * 0.03))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * (0.5 + 0.5 * np.cos(np.pi * min(step, args.steps) / args.steps)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    model.train()
    running = {}
    for step in range(args.steps):
        batch = load_window(
            random.choice(records), args.frames, args.predicted_probability, device
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction = model(batch["decoded"], batch["hubert"], batch["prosody"], batch["hidden"])
            losses = model.losses(prediction, batch["target"])
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        for name, value in losses.items():
            running[name] = running.get(name, 0.0) + float(value.detach())
        if (step + 1) % 100 == 0:
            print(json.dumps({"step": step + 1, **{name: value / 100 for name, value in running.items()}}))
            running.clear()
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), destination)


if __name__ == "__main__":
    main()
