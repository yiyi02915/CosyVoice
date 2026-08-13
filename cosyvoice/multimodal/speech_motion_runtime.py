"""Inference wrapper for speech + text to 25 FPS motion."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Sequence

import torch

from cosyvoice.multimodal.motion_tokenizer import MotionTokenizer
from cosyvoice.multimodal.speech_motion_lm import SpeechTextToMotionLM


class SpeechTextToMotionRuntime:
    """Tokenize inputs, autoregress motion IDs, and decode frozen FSQ tokens."""

    def __init__(
        self,
        lm: SpeechTextToMotionLM,
        text_tokenizer: Callable[[str], Any],
        speech_tokenizer: Callable[[torch.Tensor], Any],
        motion_tokenizer: MotionTokenizer,
        frame_rate: int = 25,
    ) -> None:
        if not hasattr(motion_tokenizer, "decode_tokens"):
            raise TypeError(
                "motion_tokenizer must expose decode_tokens([B,T]) for inference"
            )
        if motion_tokenizer.vocab_size != lm.motion_vocab_size:
            raise ValueError(
                "LM motion vocab does not match frozen tokenizer contract"
            )
        if int(frame_rate) != 25:
            raise ValueError("Stage 1 runtime requires 25 FPS motion")
        self.lm = lm
        self.lm.enable_lora_for_inference()
        self.text_tokenizer = text_tokenizer
        self.speech_tokenizer = speech_tokenizer
        self.motion_tokenizer = motion_tokenizer
        self.frame_rate = int(frame_rate)

    @staticmethod
    def _token_vector(value: Any, name: str) -> torch.Tensor:
        if isinstance(value, dict):
            for field in ("input_ids", "tokens", "speech_token"):
                if field in value:
                    value = value[field]
                    break
        value = torch.as_tensor(value, dtype=torch.long).reshape(-1)
        if value.numel() == 0:
            raise ValueError(f"{name} produced no tokens")
        return value

    @torch.inference_mode()
    def generate_motion(
        self,
        speech: torch.Tensor,
        text: str,
        mode: str = "stream",
        chunk_frames: int = 25,
        temperature: float = 0.0,
        top_k: int = 1,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        if mode not in {"stream", "offline"}:
            raise ValueError("mode must be 'stream' or 'offline'")
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive")
        text_token = self._token_vector(self.text_tokenizer(text), "text")
        speech_token = self._token_vector(
            self.speech_tokenizer(speech), "speech"
        )
        motion_token = self.lm.generate_motion_tokens(
            text_token=text_token,
            speech_token=speech_token,
            temperature=temperature,
            top_k=top_k,
        )
        decoded = self.motion_tokenizer.decode_tokens(
            motion_token.unsqueeze(0).to(self.motion_tokenizer.device)
        )[0].cpu()
        step = decoded.size(0) if mode == "offline" else int(chunk_frames)
        for start in range(0, decoded.size(0), step):
            end = min(start + step, decoded.size(0))
            yield {
                "motion_token": motion_token[start:end].cpu(),
                "motion_chunk": decoded[start:end],
                "timestamps": torch.arange(
                    start, end, dtype=torch.float32
                ) / float(self.frame_rate),
            }


def generate_speech_text_to_motion(
    runtime: SpeechTextToMotionRuntime, **kwargs: Any
):
    return runtime.generate_motion(**kwargs)
