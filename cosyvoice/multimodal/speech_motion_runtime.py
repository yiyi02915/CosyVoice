"""Inference wrapper for speech + text to 25 FPS motion."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Optional

import torch

from cosyvoice.multimodal.motion_tokenizer import MotionTokenizer
from cosyvoice.multimodal.speech_motion_lm import SpeechTextToMotionLM
from cosyvoice.multimodal.motion_refiner import CausalMotionRefiner


class SpeechTextToMotionRuntime:
    """Tokenize inputs, autoregress motion IDs, and decode frozen FSQ tokens."""

    def __init__(
        self,
        lm: SpeechTextToMotionLM,
        text_tokenizer: Callable[[str], Any],
        speech_tokenizer: Callable[[torch.Tensor], Any],
        motion_tokenizer: MotionTokenizer,
        audio_feature_extractor: Optional[Callable[[torch.Tensor, int], Dict[str, Any]]] = None,
        motion_refiner: Optional[CausalMotionRefiner] = None,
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
        self.audio_feature_extractor = audio_feature_extractor
        self.motion_refiner = motion_refiner
        self.frame_rate = int(frame_rate)
        self.algorithmic_lookahead_ms = 80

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
        if self.audio_feature_extractor is None:
            raise RuntimeError(
                "block Stage 1 inference requires a HuBERT/prosody audio_feature_extractor"
            )
        features = self.audio_feature_extractor(speech, int(speech_token.numel()))
        hubert = torch.as_tensor(features["hubert_feature"], dtype=torch.float32)
        prosody = torch.as_tensor(features["prosody"], dtype=torch.float32)
        motion_token, query_hidden = self.lm.generate_motion_tokens(
            text_token=text_token,
            speech_token=speech_token,
            hubert_feature=hubert,
            prosody=prosody,
            temperature=temperature,
            top_k=top_k,
            return_hidden=True,
        )
        decoded = self.motion_tokenizer.decode_tokens(
            motion_token.unsqueeze(0).to(self.motion_tokenizer.device)
        )[0, :, :52]
        if self.motion_refiner is not None:
            device = next(self.motion_refiner.parameters()).device
            decoded = self.motion_refiner(
                decoded.unsqueeze(0).to(device),
                hubert.unsqueeze(0).to(device),
                prosody.unsqueeze(0).to(device),
                query_hidden.unsqueeze(0).to(device),
            )[0]
        decoded = decoded.cpu()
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
