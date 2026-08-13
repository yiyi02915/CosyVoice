"""Encode EmoVoice motion with the existing frozen causal FSQ tokenizer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch

from cosyvoice.multimodal.motion_tokenizer import (
    CausalFSQMotionTokenizerAdapter,
)


def read_records(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_motion_csv(path: Path, input_dim: int) -> np.ndarray:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None or len(header) != input_dim + 2:
            raise ValueError(
                f"{path} must contain 2 metadata + {input_dim} motion columns"
            )
        for row_number, row in enumerate(reader, 2):
            if len(row) != input_dim + 2:
                raise ValueError(f"{path}:{row_number} has {len(row)} columns")
            rows.append([float(value) for value in row[2:]])
    motion = np.asarray(rows, dtype=np.float32)
    if motion.ndim != 2 or motion.shape[0] == 0:
        raise ValueError(f"{path} contains no motion frames")
    if not np.isfinite(motion).all():
        raise ValueError(f"{path} contains NaN or infinity")
    return motion


def build_model_factory(source_root: Path):
    sys.path.insert(0, str(source_root))
    from model.motion_tokenizer import CausalMotionTokenizer

    def factory(config: Mapping[str, Any]):
        return CausalMotionTokenizer.from_config(config)

    return factory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--token-dir", required=True)
    parser.add_argument("--tokenizer-source", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dim", type=int, choices=[52, 61], default=61)
    parser.add_argument("--version", default="emovoice-causal-fsq-v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    token_dir = Path(args.token_dir).resolve()
    tokenizer_source = Path(args.tokenizer_source).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    token_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    tokenizer = CausalFSQMotionTokenizerAdapter.from_paths(
        args.config,
        args.checkpoint,
        build_model_factory(tokenizer_source),
        input_dim=args.input_dim,
        device=device,
        version=args.version,
    )
    if tokenizer.contract is None:
        raise RuntimeError("tokenizer did not expose a contract")

    with output.open("w", encoding="utf-8") as stream:
        for index, source_record in enumerate(read_records(source)):
            record = dict(source_record)
            record_id = str(record.get("id", record.get("key", f"row-{index}")))
            if "motion" in record:
                motion_path = Path(str(record["motion"]))
            elif "motion_path" in record:
                motion_path = Path(str(record["motion_path"]))
            else:
                raise ValueError(f"{record_id} has no motion/motion_path")
            motion_path = (
                motion_path
                if motion_path.is_absolute()
                else source.parent / motion_path
            ).resolve()
            if motion_path.suffix.lower() == ".npy":
                motion = np.load(motion_path, allow_pickle=False)
            elif motion_path.suffix.lower() == ".csv":
                motion = read_motion_csv(motion_path, args.input_dim)
            else:
                raise ValueError(f"unsupported motion file: {motion_path}")
            if motion.ndim != 2 or motion.shape[1] != args.input_dim:
                raise ValueError(
                    f"{motion_path} must be [T,{args.input_dim}], got {motion.shape}"
                )
            token = tokenizer.encode_coarse(
                torch.from_numpy(np.asarray(motion, dtype=np.float32)).unsqueeze(0)
            )[0]
            digest = hashlib.sha1(
                f"{index}:{record_id}".encode("utf-8")
            ).hexdigest()[:12]
            destination = token_dir / f"{digest}.motion_token.npy"
            np.save(
                destination,
                token.cpu().numpy().astype(np.int64),
                allow_pickle=False,
            )
            record["id"] = record_id
            record["motion"] = str(motion_path)
            record["motion_token"] = str(destination)
            record["motion_vocab_size"] = tokenizer.vocab_size
            record["motion_tokenizer_contract_sha256"] = tokenizer.contract.sha256
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    contract_path = output.parent / "motion_tokenizer_contract.json"
    contract_path.write_text(
        json.dumps(tokenizer.contract.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "contract": str(contract_path),
                "vocab_size": tokenizer.vocab_size,
                "input_dim": tokenizer.motion_input_dim,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
