"""Prepared-manifest data pipeline for speech + text to motion training."""

from __future__ import annotations

import json
import logging
import csv
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping

import numpy as np
import torch

from cosyvoice.multimodal.motion_tokenizer import (
    MotionTokenizerContract,
    PrecomputedMotionTokenProvider,
)
from cosyvoice.multimodal.speech_motion_sequence import (
    COSYVOICE2_SPEECH_TOKEN_SIZE,
    align_speech_motion,
)


def _resolve(value: str, base_dir: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else base_dir / path).resolve()


def _load_int_array(value: Any, base_dir: Path, field: str) -> List[int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return np.asarray(value).reshape(-1).astype(np.int64).tolist()
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an integer array or a path")
    path = _resolve(value, base_dir)
    if not path.exists():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        loaded = np.load(path, allow_pickle=False)
    elif suffix in {".pt", ".pth"}:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            if field not in loaded:
                raise KeyError(f"{path} has no {field!r} field")
            loaded = loaded[field]
        if isinstance(loaded, torch.Tensor):
            loaded = loaded.detach().cpu().numpy()
    elif suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported {field} file: {path}")
    return np.asarray(loaded).reshape(-1).astype(np.int64).tolist()


def _load_float_matrix(value: Any, base_dir: Path, field: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, (np.ndarray, list, tuple)):
        loaded = value
    elif isinstance(value, str):
        path = _resolve(value, base_dir)
        if not path.exists():
            raise FileNotFoundError(f"{field} does not exist: {path}")
        if path.suffix.lower() == ".npy":
            loaded = np.load(path, allow_pickle=False)
        elif path.suffix.lower() in {".pt", ".pth"}:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(loaded, Mapping):
                loaded = loaded[field]
            if isinstance(loaded, torch.Tensor):
                loaded = loaded.detach().cpu().numpy()
        elif path.suffix.lower() == ".csv":
            rows = []
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None)
                if header is None or len(header) < 54:
                    raise ValueError(f"{field} CSV requires 2 metadata + 52 motion columns")
                for row in reader:
                    rows.append([float(item) for item in row[2:]])
            loaded = rows
        else:
            raise ValueError(f"unsupported {field} file: {path}")
    else:
        raise TypeError(f"{field} must be a float matrix or a path")
    result = np.asarray(loaded, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] == 0 or not np.isfinite(result).all():
        raise ValueError(f"{field} must be a finite non-empty matrix")
    return result


def _read_json_records(path: Path) -> List[Mapping[str, Any]]:
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else [value]
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            logging.warning("skip malformed JSON at %s:%d: %s", path, line_number, error)
    return records


def normalize_speech_motion_record(
    record: Mapping[str, Any],
    base_dir: Path,
    contract: MotionTokenizerContract,
    provider: PrecomputedMotionTokenProvider,
    max_frames: int,
    mode: str = "train",
    history_frames: int = 24,
    hubert_dim: int = 768,
    require_audio_features: bool = True,
) -> Dict[str, Any]:
    required = ("id", "text", "text_token", "speech_token", "motion_token")
    missing = [name for name in required if name not in record]
    if missing:
        raise KeyError(f"record is missing {missing}")
    record_id = str(record["id"]).strip()
    text = str(record["text"]).strip()
    if not record_id or not text:
        raise ValueError("id and text cannot be empty")
    declared_hash = str(record.get("motion_tokenizer_contract_sha256", ""))
    if declared_hash != contract.sha256:
        raise ValueError(
            "motion_tokenizer_contract_sha256 does not match the training contract"
        )
    text_token = _load_int_array(record["text_token"], base_dir, "text_token")
    speech_token = _load_int_array(
        record["speech_token"], base_dir, "speech_token"
    )
    motion_token = provider.load(
        record["motion_token"], base_dir, field="motion_token"
    )[0].tolist()
    if not text_token or any(token < 0 for token in text_token):
        raise ValueError("text_token must contain non-negative tokens")
    if not speech_token or any(
        token < 0 or token >= COSYVOICE2_SPEECH_TOKEN_SIZE
        for token in speech_token
    ):
        raise ValueError("speech_token is outside CosyVoice2 [0,6561)")
    speech_token, motion_token = align_speech_motion(
        speech_token, motion_token, contract.vocab_size
    )
    motion_value = None
    if "motion_52" in record or "motion" in record:
        motion_value = _load_float_matrix(
            record.get("motion_52", record.get("motion")), base_dir, "motion_52"
        )
        if motion_value.shape[1] < 52:
            raise ValueError(f"motion must have at least 52 channels, got {motion_value.shape}")
        motion_value = motion_value[:, :52]
    hubert = None
    prosody = None
    if "hubert_feature" in record:
        hubert = _load_float_matrix(record["hubert_feature"], base_dir, "hubert_feature")
        if hubert.shape[1] != hubert_dim:
            raise ValueError(f"hubert_feature must have {hubert_dim} channels")
    if "prosody" in record:
        prosody = _load_float_matrix(record["prosody"], base_dir, "prosody")
        if prosody.shape[1] != 4:
            raise ValueError("prosody must be [T,4]")
    if require_audio_features and (motion_value is None or hubert is None or prosody is None):
        raise ValueError("block Stage 1 requires motion_52, hubert_feature, and prosody")
    arrays = [value for value in (motion_value, hubert, prosody) if value is not None]
    for value in arrays:
        difference = abs(value.shape[0] - len(speech_token))
        if difference > 1:
            raise ValueError(f"continuous feature differs from tokens by {difference} frames")
    aligned_length = min([len(speech_token)] + [value.shape[0] for value in arrays])
    speech_token = speech_token[:aligned_length]
    motion_token = motion_token[:aligned_length]
    arrays = [value[:aligned_length] for value in arrays]
    if motion_value is not None:
        motion_value = motion_value[:aligned_length]
    if hubert is not None:
        hubert = hubert[:aligned_length]
    if prosody is not None:
        prosody = prosody[:aligned_length]
    valid_mask = None
    if "valid_mask" in record:
        valid_mask = [
            bool(item)
            for item in _load_int_array(
                record["valid_mask"], base_dir, "valid_mask"
            )
        ]
        if len(valid_mask) < len(speech_token):
            raise ValueError("valid_mask is shorter than aligned speech/motion")
        valid_mask = valid_mask[: len(speech_token)]
        valid_length = sum(valid_mask)
        if valid_mask != [True] * valid_length + [False] * (
            len(valid_mask) - valid_length
        ):
            raise ValueError("valid_mask may contain trailing padding only")
        if valid_length == 0:
            raise ValueError("record has no valid frames")
        speech_token = speech_token[:valid_length]
        motion_token = motion_token[:valid_length]
    frame_count = min(len(speech_token), int(max_frames))
    if frame_count <= 0:
        raise ValueError("max_frames must be positive")
    if len(speech_token) > frame_count:
        maximum_start = len(speech_token) - frame_count
        start = random.randint(0, maximum_start) if mode == "train" else maximum_start // 2
    else:
        start = 0
    end = start + frame_count
    history_start = max(0, start - int(history_frames))
    output: Dict[str, Any] = {
        "utt": record_id,
        "task": "speech_text_to_motion_block",
        "text": text,
        "text_token": text_token,
        "speech_token": speech_token[start:end],
        "motion_token": motion_token[start:end],
        "history_motion_token": motion_token[history_start:start],
        "emotion": str(record.get("emotion", "unknown")),
        "loss_scale": float(record.get("loss_scale", 1.0)),
    }
    if motion_value is not None:
        output["motion_52"] = motion_value[start:end]
    if hubert is not None:
        output["hubert_feature"] = hubert[start:end]
    if prosody is not None:
        output["prosody"] = prosody[start:end]
    return output


def speech_motion_jsonl_opener(
    data: Iterable[Mapping[str, Any]],
    mode: str = "train",
    motion_tokenizer_contract: str | None = None,
    max_frames: int = 96,
    history_frames: int = 24,
    hubert_dim: int = 768,
    require_audio_features: bool = True,
) -> Iterator[Dict[str, Any]]:
    if not motion_tokenizer_contract:
        raise ValueError("motion_tokenizer_contract is required")
    contract = MotionTokenizerContract.from_json(motion_tokenizer_contract)
    provider = PrecomputedMotionTokenProvider(contract)
    for source in data:
        path = Path(str(source["src"])).resolve()
        if not path.exists():
            logging.warning("skip missing speech-motion source %s", path)
            continue
        for index, raw in enumerate(_read_json_records(path)):
            try:
                yield normalize_speech_motion_record(
                    raw,
                    path.parent,
                    contract,
                    provider,
                    max_frames,
                    mode=mode,
                    history_frames=history_frames,
                    hubert_dim=hubert_dim,
                    require_audio_features=require_audio_features,
                )
            except Exception as error:
                logging.warning(
                    "skip invalid speech-motion record %s:%d: %s",
                    path,
                    index,
                    error,
                )


def _slots(example: Mapping[str, Any]) -> int:
    return (
        len(example["text_token"])
        + 3 * len(example["speech_token"])
        + len(example.get("history_motion_token", []))
        + 2
    )


def speech_motion_batch(
    data: Iterable[Mapping[str, Any]],
    max_slots_in_batch: int = 12000,
    mode: str = "train",
) -> Iterator[List[Dict[str, Any]]]:
    del mode
    batch: List[Dict[str, Any]] = []
    longest = 0
    for example in data:
        slots = _slots(example)
        candidate_longest = max(longest, slots)
        if batch and candidate_longest * (len(batch) + 1) > max_slots_in_batch:
            yield batch
            batch = [dict(example)]
            longest = slots
        else:
            batch.append(dict(example))
            longest = candidate_longest
    if batch:
        yield batch


def speech_motion_padding(
    data: Iterable[List[Mapping[str, Any]]],
    mode: str = "train",
    gan: bool = False,
    dpo: bool = False,
) -> Iterator[Dict[str, Any]]:
    del mode
    if gan or dpo:
        raise ValueError("speech_motion_padding does not support GAN or DPO")
    for examples in data:
        yield {
            "utts": [str(example["utt"]) for example in examples],
            "examples": [dict(example) for example in examples],
        }
