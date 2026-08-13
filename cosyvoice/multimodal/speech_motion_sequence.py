"""Causal packing for Stage-1 speech + text to autoregressive motion.

The complete teacher-forced sequence is::

    BOS, text_1, ..., text_L, TASK,
    speech_1, motion_1, speech_2, motion_2, ..., speech_T, motion_T

Speech is observed input and never receives a loss.  ``motion_t`` is predicted
from the hidden state at ``speech_t`` and is then fed back before
``speech_(t+1)``.  Consequently the model can use the complete text, current
and past speech, and past generated motion, but it cannot read future speech.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, List, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from cosyvoice.utils.common import IGNORE_ID


COSYVOICE2_SPEECH_TOKEN_SIZE = 6561


class SpeechMotionModality(IntEnum):
    CONTROL = 0
    TEXT = 1
    SPEECH = 2
    MOTION = 3
    PAD = 4


class SpeechMotionControl(IntEnum):
    BOS = 0
    TASK = 1


@dataclass(frozen=True)
class SpeechMotionEvent:
    token_id: int
    modality: SpeechMotionModality
    predict_motion: bool = False


@dataclass
class PackedSpeechMotionBatch:
    token_ids: Tensor
    modalities: Tensor
    lengths: Tensor
    motion_targets: Tensor
    sample_weights: Tensor
    tasks: List[str]

    def to(self, device: torch.device | str | int) -> "PackedSpeechMotionBatch":
        return PackedSpeechMotionBatch(
            token_ids=self.token_ids.to(device),
            modalities=self.modalities.to(device),
            lengths=self.lengths.to(device),
            motion_targets=self.motion_targets.to(device),
            sample_weights=self.sample_weights.to(device),
            tasks=self.tasks,
        )


def _tokens(value: Any, name: str) -> List[int]:
    if isinstance(value, Tensor):
        if value.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        value = value.detach().cpu().tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a tensor or sequence")
    return [int(item) for item in value]


def _text(value: Any) -> List[int]:
    result = _tokens(value, "text_token")
    if not result or any(token < 0 for token in result):
        raise ValueError("text_token must contain non-negative tokens")
    return result


def _speech(value: Any) -> List[int]:
    result = _tokens(value, "speech_token")
    if not result or any(
        token < 0 or token >= COSYVOICE2_SPEECH_TOKEN_SIZE for token in result
    ):
        raise ValueError(
            "speech_token must contain CosyVoice2 tokens in [0,6561)"
        )
    return result


def _motion(value: Any, motion_vocab_size: int) -> List[int]:
    result = _tokens(value, "motion_token")
    if not result or any(
        token < 0 or token >= motion_vocab_size for token in result
    ):
        raise ValueError(
            f"motion_token must contain tokens in [0,{motion_vocab_size})"
        )
    return result


def align_speech_motion(
    speech: Any, motion: Any, motion_vocab_size: int
) -> tuple[List[int], List[int]]:
    speech_tokens = _speech(speech)
    motion_tokens = _motion(motion, motion_vocab_size)
    difference = abs(len(speech_tokens) - len(motion_tokens))
    if difference > 1:
        raise ValueError(
            f"speech/motion differ by {difference} frames; only a one-frame "
            "trim is allowed"
        )
    length = min(len(speech_tokens), len(motion_tokens))
    if length == 0:
        raise ValueError("aligned speech/motion cannot be empty")
    return speech_tokens[:length], motion_tokens[:length]


def speech_motion_events(
    example: Mapping[str, Any], motion_vocab_size: int
) -> List[SpeechMotionEvent]:
    text_tokens = _text(example["text_token"])
    speech_tokens, motion_tokens = align_speech_motion(
        example["speech_token"], example["motion_token"], motion_vocab_size
    )
    events = [
        SpeechMotionEvent(
            int(SpeechMotionControl.BOS), SpeechMotionModality.CONTROL
        )
    ]
    events.extend(
        SpeechMotionEvent(token, SpeechMotionModality.TEXT)
        for token in text_tokens
    )
    events.append(
        SpeechMotionEvent(
            int(SpeechMotionControl.TASK), SpeechMotionModality.CONTROL
        )
    )
    for speech_token, motion_token in zip(speech_tokens, motion_tokens):
        events.append(
            SpeechMotionEvent(speech_token, SpeechMotionModality.SPEECH)
        )
        events.append(
            SpeechMotionEvent(
                motion_token,
                SpeechMotionModality.MOTION,
                predict_motion=True,
            )
        )
    return events


def _events_to_tensors(
    events: Sequence[SpeechMotionEvent],
) -> tuple[Tensor, Tensor, Tensor]:
    if len(events) < 2:
        raise ValueError("a speech-motion sequence needs at least two events")
    inputs = events[:-1]
    next_events = events[1:]
    token_ids = torch.tensor(
        [int(event.token_id) for event in inputs], dtype=torch.long
    )
    modalities = torch.tensor(
        [int(event.modality) for event in inputs], dtype=torch.long
    )
    motion_targets = torch.full_like(token_ids, IGNORE_ID)
    for index, event in enumerate(next_events):
        if event.predict_motion:
            if event.modality != SpeechMotionModality.MOTION:
                raise AssertionError("only motion events may be predicted")
            motion_targets[index] = int(event.token_id)
    return token_ids, modalities, motion_targets


def pack_speech_motion_examples(
    examples: Sequence[Mapping[str, Any]], motion_vocab_size: int
) -> PackedSpeechMotionBatch:
    if not examples:
        raise ValueError("examples cannot be empty")
    token_ids: List[Tensor] = []
    modalities: List[Tensor] = []
    motion_targets: List[Tensor] = []
    weights: List[float] = []
    tasks: List[str] = []
    for example in examples:
        packed = _events_to_tensors(
            speech_motion_events(example, motion_vocab_size)
        )
        token_ids.append(packed[0])
        modalities.append(packed[1])
        motion_targets.append(packed[2])
        weights.append(float(example.get("loss_scale", 1.0)))
        tasks.append(str(example.get("task", "speech_text_to_motion")))
    lengths = torch.tensor(
        [tokens.numel() for tokens in token_ids], dtype=torch.int32
    )
    return PackedSpeechMotionBatch(
        token_ids=pad_sequence(token_ids, batch_first=True, padding_value=0),
        modalities=pad_sequence(
            modalities,
            batch_first=True,
            padding_value=int(SpeechMotionModality.PAD),
        ),
        lengths=lengths,
        motion_targets=pad_sequence(
            motion_targets, batch_first=True, padding_value=IGNORE_ID
        ),
        sample_weights=torch.tensor(weights, dtype=torch.float32),
        tasks=tasks,
    )


def speech_motion_prefix_events(text_token: Any) -> List[SpeechMotionEvent]:
    events = [
        SpeechMotionEvent(
            int(SpeechMotionControl.BOS), SpeechMotionModality.CONTROL
        )
    ]
    events.extend(
        SpeechMotionEvent(token, SpeechMotionModality.TEXT)
        for token in _text(text_token)
    )
    events.append(
        SpeechMotionEvent(
            int(SpeechMotionControl.TASK), SpeechMotionModality.CONTROL
        )
    )
    return events
