"""Block-causal packing for Stage-1 text + audio to motion.

Each target block is packed as::

    A1 A2 A3 Q1 Q2 Q3 M1 M2 M3

The three query states predict the three motion IDs in parallel.  Ground-truth
motion IDs are context for the *next* block only.  Thus the earliest prediction
sees two 25 Hz audio frames of lookahead (80 ms), but no future motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, List, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from cosyvoice.utils.common import IGNORE_ID


COSYVOICE2_SPEECH_TOKEN_SIZE = 6561
MOTION_DIM = 52


class SpeechMotionModality(IntEnum):
    CONTROL = 0
    TEXT = 1
    SPEECH = 2
    MOTION = 3
    QUERY = 4
    PAD = 5


class SpeechMotionControl(IntEnum):
    BOS = 0
    TASK = 1


@dataclass(frozen=True)
class SpeechMotionEvent:
    token_id: int
    modality: SpeechMotionModality
    frame_index: int = -1
    motion_target: int = IGNORE_ID


@dataclass
class PackedSpeechMotionBatch:
    token_ids: Tensor
    modalities: Tensor
    lengths: Tensor
    motion_targets: Tensor
    frame_indices: Tensor
    motion_values: Tensor
    hubert_features: Tensor
    prosody_features: Tensor
    sample_weights: Tensor
    tasks: List[str]

    def to(self, device: torch.device | str | int) -> "PackedSpeechMotionBatch":
        return PackedSpeechMotionBatch(
            token_ids=self.token_ids.to(device),
            modalities=self.modalities.to(device),
            lengths=self.lengths.to(device),
            motion_targets=self.motion_targets.to(device),
            frame_indices=self.frame_indices.to(device),
            motion_values=self.motion_values.to(device),
            hubert_features=self.hubert_features.to(device),
            prosody_features=self.prosody_features.to(device),
            sample_weights=self.sample_weights.to(device),
            tasks=self.tasks,
        )


def _tokens(value: Any, name: str) -> List[int]:
    if isinstance(value, Tensor):
        if value.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = np.asarray(value).reshape(-1).tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a tensor or sequence")
    return [int(item) for item in value]


def _matrix(value: Any, name: str, width: int, length: int) -> Tensor:
    if value is None:
        return torch.zeros(length, width, dtype=torch.float32)
    result = torch.as_tensor(value, dtype=torch.float32)
    if result.ndim != 2 or result.size(1) != width:
        raise ValueError(f"{name} must have shape [T,{width}], got {tuple(result.shape)}")
    if result.size(0) != length:
        raise ValueError(f"{name} has {result.size(0)} frames, expected {length}")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return result


def _text(value: Any) -> List[int]:
    result = _tokens(value, "text_token")
    if not result or any(token < 0 for token in result):
        raise ValueError("text_token must contain non-negative tokens")
    return result


def _speech(value: Any) -> List[int]:
    result = _tokens(value, "speech_token")
    if not result or any(token < 0 or token >= COSYVOICE2_SPEECH_TOKEN_SIZE for token in result):
        raise ValueError("speech_token must contain CosyVoice2 tokens in [0,6561)")
    return result


def _motion(value: Any, motion_vocab_size: int) -> List[int]:
    result = _tokens(value, "motion_token")
    if not result or any(token < 0 or token >= motion_vocab_size for token in result):
        raise ValueError(f"motion_token must contain tokens in [0,{motion_vocab_size})")
    return result


def align_speech_motion(
    speech: Any, motion: Any, motion_vocab_size: int
) -> tuple[List[int], List[int]]:
    speech_tokens = _speech(speech)
    motion_tokens = _motion(motion, motion_vocab_size)
    difference = abs(len(speech_tokens) - len(motion_tokens))
    if difference > 1:
        raise ValueError(
            f"speech/motion differ by {difference} frames; only a one-frame trim is allowed"
        )
    length = min(len(speech_tokens), len(motion_tokens))
    if length == 0:
        raise ValueError("aligned speech/motion cannot be empty")
    return speech_tokens[:length], motion_tokens[:length]


def speech_motion_events(
    example: Mapping[str, Any], motion_vocab_size: int, block_size: int = 3
) -> List[SpeechMotionEvent]:
    if block_size != 3:
        raise ValueError("Stage 1 currently requires block_size=3")
    text_tokens = _text(example["text_token"])
    speech_tokens, motion_tokens = align_speech_motion(
        example["speech_token"], example["motion_token"], motion_vocab_size
    )
    events = [SpeechMotionEvent(int(SpeechMotionControl.BOS), SpeechMotionModality.CONTROL)]
    events.extend(SpeechMotionEvent(token, SpeechMotionModality.TEXT) for token in text_tokens)
    events.append(SpeechMotionEvent(int(SpeechMotionControl.TASK), SpeechMotionModality.CONTROL))

    for token in _tokens(example.get("history_motion_token", []), "history_motion_token"):
        if token < 0 or token >= motion_vocab_size:
            raise ValueError("history_motion_token is outside the motion vocabulary")
        events.append(SpeechMotionEvent(token, SpeechMotionModality.MOTION))

    for start in range(0, len(speech_tokens), block_size):
        end = min(start + block_size, len(speech_tokens))
        for frame in range(start, end):
            events.append(SpeechMotionEvent(speech_tokens[frame], SpeechMotionModality.SPEECH, frame))
        for slot, frame in enumerate(range(start, end)):
            events.append(
                SpeechMotionEvent(
                    slot,
                    SpeechMotionModality.QUERY,
                    frame,
                    motion_target=motion_tokens[frame],
                )
            )
        for frame in range(start, end):
            events.append(SpeechMotionEvent(motion_tokens[frame], SpeechMotionModality.MOTION, frame))
    return events


def _events_to_tensors(events: Sequence[SpeechMotionEvent]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if len(events) < 3:
        raise ValueError("a speech-motion sequence needs a non-empty prefix")
    token_ids = torch.tensor([int(event.token_id) for event in events], dtype=torch.long)
    modalities = torch.tensor([int(event.modality) for event in events], dtype=torch.long)
    motion_targets = torch.tensor([int(event.motion_target) for event in events], dtype=torch.long)
    frame_indices = torch.tensor([int(event.frame_index) for event in events], dtype=torch.long)
    return token_ids, modalities, motion_targets, frame_indices


def pack_speech_motion_examples(
    examples: Sequence[Mapping[str, Any]],
    motion_vocab_size: int,
    block_size: int = 3,
    hubert_dim: int = 768,
) -> PackedSpeechMotionBatch:
    if not examples:
        raise ValueError("examples cannot be empty")
    token_ids: List[Tensor] = []
    modalities: List[Tensor] = []
    motion_targets: List[Tensor] = []
    frame_indices: List[Tensor] = []
    motion_values: List[Tensor] = []
    hubert_features: List[Tensor] = []
    prosody_features: List[Tensor] = []
    weights: List[float] = []
    tasks: List[str] = []
    for example in examples:
        speech, motion = align_speech_motion(
            example["speech_token"], example["motion_token"], motion_vocab_size
        )
        length = len(speech)
        packed = _events_to_tensors(speech_motion_events(example, motion_vocab_size, block_size))
        token_ids.append(packed[0])
        modalities.append(packed[1])
        motion_targets.append(packed[2])
        frame_indices.append(packed[3])
        motion_values.append(_matrix(example.get("motion_52"), "motion_52", MOTION_DIM, length))
        hubert_features.append(_matrix(example.get("hubert_feature"), "hubert_feature", hubert_dim, length))
        prosody_features.append(_matrix(example.get("prosody"), "prosody", 4, length))
        weights.append(float(example.get("loss_scale", 1.0)))
        tasks.append(str(example.get("task", "speech_text_to_motion_block")))
    lengths = torch.tensor([tokens.numel() for tokens in token_ids], dtype=torch.int32)
    return PackedSpeechMotionBatch(
        token_ids=pad_sequence(token_ids, batch_first=True, padding_value=0),
        modalities=pad_sequence(modalities, batch_first=True, padding_value=int(SpeechMotionModality.PAD)),
        lengths=lengths,
        motion_targets=pad_sequence(motion_targets, batch_first=True, padding_value=IGNORE_ID),
        frame_indices=pad_sequence(frame_indices, batch_first=True, padding_value=-1),
        motion_values=pad_sequence(motion_values, batch_first=True, padding_value=0.0),
        hubert_features=pad_sequence(hubert_features, batch_first=True, padding_value=0.0),
        prosody_features=pad_sequence(prosody_features, batch_first=True, padding_value=0.0),
        sample_weights=torch.tensor(weights, dtype=torch.float32),
        tasks=tasks,
    )


def speech_motion_prefix_events(text_token: Any) -> List[SpeechMotionEvent]:
    events = [SpeechMotionEvent(int(SpeechMotionControl.BOS), SpeechMotionModality.CONTROL)]
    events.extend(SpeechMotionEvent(token, SpeechMotionModality.TEXT) for token in _text(text_token))
    events.append(SpeechMotionEvent(int(SpeechMotionControl.TASK), SpeechMotionModality.CONTROL))
    return events
