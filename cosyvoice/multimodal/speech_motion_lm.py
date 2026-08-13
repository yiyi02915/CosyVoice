"""CosyVoice2 backbone adapted for speech + text to AR motion tokens."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from cosyvoice.multimodal.lora import LoRALinear, inject_lora
from cosyvoice.multimodal.speech_motion_sequence import (
    PackedSpeechMotionBatch,
    SpeechMotionControl,
    SpeechMotionEvent,
    SpeechMotionModality,
    pack_speech_motion_examples,
    speech_motion_prefix_events,
)
from cosyvoice.utils.common import IGNORE_ID


def _set_trainable(module: nn.Module, value: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = value


class SpeechTextToMotionLM(nn.Module):
    """Predict a motion token after every observed 25 Hz speech token.

    Official CosyVoice2 speech embeddings and Qwen2 weights are reused.  The
    official speech decoder is retained only for checkpoint compatibility and
    is frozen: this task never predicts speech.  Motion IDs always use a
    separate embedding and decoder.
    """

    def __init__(
        self,
        llm_input_size: int,
        llm_output_size: int,
        speech_token_size: int,
        llm: nn.Module,
        sampling: Optional[Callable] = None,
        motion_vocab_size: int = 1000,
        control_vocab_size: int = len(SpeechMotionControl),
        stage1_warmup_epochs: int = 2,
        sync_dim: int = 128,
        sync_weight: float = 0.1,
        sync_margin: float = 0.2,
        history_motion_dropout: float = 0.15,
        new_module_lr: float = 1e-4,
        lora_lr: float = 1e-5,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        enable_lora: bool = True,
        **_: Any,
    ) -> None:
        super().__init__()
        self.llm_input_size = int(llm_input_size)
        self.llm_output_size = int(llm_output_size)
        self.speech_token_size = int(speech_token_size)
        self.motion_vocab_size = int(motion_vocab_size)
        if self.motion_vocab_size <= 1:
            raise ValueError("motion_vocab_size must be greater than one")
        self.stage1_warmup_epochs = int(stage1_warmup_epochs)
        self.sync_weight = float(sync_weight)
        self.sync_margin = float(sync_margin)
        self.history_motion_dropout = float(history_motion_dropout)
        if not 0.0 <= self.history_motion_dropout < 1.0:
            raise ValueError("history_motion_dropout must be in [0,1)")
        self.new_module_lr = float(new_module_lr)
        self.lora_lr = float(lora_lr)
        self.current_epoch = 0
        self._warmup = True

        # Exact official CosyVoice2 checkpoint-facing shapes.
        self.sos = 0
        self.task_id = 1
        self.eos_token = self.speech_token_size
        self.fill_token = self.speech_token_size + 2
        self.llm_embedding = nn.Embedding(2, self.llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(
            self.llm_output_size, self.speech_token_size + 3
        )
        self.speech_embedding = nn.Embedding(
            self.speech_token_size + 3, self.llm_input_size
        )
        self.stop_token_ids = [
            self.speech_token_size + index for index in range(3)
        ]
        self.sampling = sampling

        self.motion_mask_token = self.motion_vocab_size
        self.motion_embedding = nn.Embedding(
            self.motion_vocab_size + 1, self.llm_input_size
        )
        self.motion_decoder = nn.Linear(
            self.llm_output_size, self.motion_vocab_size
        )
        self.control_embedding = nn.Embedding(
            control_vocab_size, self.llm_input_size
        )
        self.modality_embedding = nn.Embedding(
            len(SpeechMotionModality), self.llm_input_size
        )
        self.sync_speech_projection = nn.Linear(self.llm_input_size, sync_dim)
        self.sync_motion_projection = nn.Linear(self.llm_input_size, sync_dim)
        nn.init.zeros_(self.modality_embedding.weight)

        self.lora_modules = (
            inject_lora(
                self.llm,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            if enable_lora
            else []
        )
        _set_trainable(self.llm, False)
        _set_trainable(self.llm_embedding, False)
        _set_trainable(self.speech_embedding, False)
        _set_trainable(self.llm_decoder, False)
        for module in self._new_modules():
            _set_trainable(module, True)
        for module in self.modules():
            if isinstance(module, LoRALinear):
                _set_trainable(module.lora_a, True)
                _set_trainable(module.lora_b, True)
                module.active = False

    def _new_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.motion_embedding,
            self.motion_decoder,
            self.control_embedding,
            self.modality_embedding,
            self.sync_speech_projection,
            self.sync_motion_projection,
        )

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)
        self._warmup = self.current_epoch < self.stage1_warmup_epochs
        self._set_lora_active(not self._warmup)

    def _set_lora_active(self, value: bool) -> None:
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.active = bool(value)

    def enable_lora_for_inference(self) -> None:
        """Enable trained adapters after loading a Stage 1 checkpoint."""

        self._warmup = False
        self._set_lora_active(True)

    def parameter_groups(self) -> List[Dict[str, Any]]:
        seen: set[int] = set()

        def unique(parameters: Iterable[nn.Parameter]) -> List[nn.Parameter]:
            result = []
            for parameter in parameters:
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter))
                    result.append(parameter)
            return result

        new_parameters = unique(
            parameter
            for module in self._new_modules()
            for parameter in module.parameters()
        )
        lora_parameters = unique(
            parameter
            for module in self.modules()
            if isinstance(module, LoRALinear)
            for parameter in (module.lora_a.weight, module.lora_b.weight)
        )
        groups: List[Dict[str, Any]] = []
        if new_parameters:
            groups.append(
                {
                    "params": new_parameters,
                    "lr": self.new_module_lr,
                    "name": "motion_modules",
                }
            )
        if lora_parameters:
            groups.append(
                {"params": lora_parameters, "lr": self.lora_lr, "name": "lora"}
            )
        return groups

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):
        remapped = dict(state_dict)
        for name, module in self.named_modules():
            if not isinstance(module, LoRALinear):
                continue
            for suffix in ("weight", "bias"):
                official_key = f"{name}.{suffix}"
                wrapped_key = f"{name}.base.{suffix}"
                if official_key in remapped and wrapped_key not in remapped:
                    remapped[wrapped_key] = remapped.pop(official_key)
        expected = {
            "llm_embedding.weight": self.llm_embedding.weight.shape,
            "speech_embedding.weight": self.speech_embedding.weight.shape,
            "llm_decoder.weight": self.llm_decoder.weight.shape,
            "llm_decoder.bias": self.llm_decoder.bias.shape,
        }
        present = [key for key in expected if key in remapped]
        if present:
            missing = [key for key in expected if key not in remapped]
            if missing:
                raise RuntimeError(
                    "checkpoint is not a complete CosyVoice2 Qwen2LM state; "
                    f"missing {missing}"
                )
            incompatible = {
                key: (tuple(remapped[key].shape), tuple(shape))
                for key, shape in expected.items()
                if tuple(remapped[key].shape) != tuple(shape)
            }
            if incompatible:
                raise RuntimeError(
                    "checkpoint speech layers do not match CosyVoice2: "
                    f"{incompatible}"
                )
        return super().load_state_dict(remapped, strict=strict)

    def _text_embedding(self, token: Tensor) -> Tensor:
        current: Any = self.llm
        for name in ("model", "model", "embed_tokens"):
            if not hasattr(current, name):
                break
            current = getattr(current, name)
        if callable(current):
            return current(token)
        if hasattr(self.llm, "embed_tokens"):
            return self.llm.embed_tokens(token)
        raise AttributeError(
            "Qwen2 backbone must expose model.model.embed_tokens or embed_tokens"
        )

    def _embed_packed(self, packed: PackedSpeechMotionBatch) -> Tensor:
        ids = packed.token_ids
        output = torch.zeros(
            ids.size(0),
            ids.size(1),
            self.llm_input_size,
            device=ids.device,
            dtype=self.speech_embedding.weight.dtype,
        )
        text_mask = packed.modalities == int(SpeechMotionModality.TEXT)
        speech_mask = packed.modalities == int(SpeechMotionModality.SPEECH)
        motion_mask = packed.modalities == int(SpeechMotionModality.MOTION)
        control_mask = packed.modalities == int(SpeechMotionModality.CONTROL)
        if torch.any(text_mask):
            output[text_mask] = self._text_embedding(ids[text_mask])
        if torch.any(speech_mask):
            output[speech_mask] = self.speech_embedding(ids[speech_mask])
        if torch.any(motion_mask):
            motion_ids = ids[motion_mask]
            if self.training and self.history_motion_dropout > 0:
                drop = torch.rand(
                    motion_ids.shape, device=motion_ids.device
                ) < self.history_motion_dropout
                motion_ids = motion_ids.masked_fill(drop, self.motion_mask_token)
            output[motion_mask] = self.motion_embedding(motion_ids)
        if torch.any(control_mask):
            bos = control_mask & (ids == int(SpeechMotionControl.BOS))
            task = control_mask & (ids == int(SpeechMotionControl.TASK))
            if torch.any(bos):
                output[bos] = self.llm_embedding.weight[self.sos]
            if torch.any(task):
                output[task] = self.llm_embedding.weight[self.task_id]
        output = output + self.modality_embedding(
            packed.modalities.clamp_max(len(SpeechMotionModality) - 1)
        )
        padding = packed.modalities == int(SpeechMotionModality.PAD)
        return output.masked_fill(padding.unsqueeze(-1), 0.0)

    @staticmethod
    def _weighted_ce(
        logits: Tensor, targets: Tensor, sample_weights: Tensor
    ) -> Tensor:
        token_loss = F.cross_entropy(
            logits.transpose(1, 2),
            targets,
            ignore_index=IGNORE_ID,
            reduction="none",
        )
        valid = targets != IGNORE_ID
        if not torch.any(valid):
            return logits.sum() * 0.0
        weights = sample_weights.unsqueeze(1).to(token_loss.dtype)
        weighted_valid = valid.to(token_loss.dtype) * weights
        return (token_loss * weighted_valid).sum() / weighted_valid.sum().clamp_min(1.0)

    @staticmethod
    def _accuracy(logits: Tensor, targets: Tensor) -> Tensor:
        valid = targets != IGNORE_ID
        if not torch.any(valid):
            return logits.new_zeros(())
        return (
            logits.argmax(-1)[valid] == targets[valid]
        ).float().mean()

    def forward(self, batch: Mapping[str, Any], device: Any) -> Dict[str, Tensor]:
        examples = batch.get("examples")
        if not isinstance(examples, Sequence) or not examples:
            raise ValueError("speech-motion batch must contain examples")
        packed = pack_speech_motion_examples(
            examples, self.motion_vocab_size
        ).to(device)
        hidden = self.llm(self._embed_packed(packed), packed.lengths)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        logits = self.motion_decoder(hidden)
        motion_ce = self._weighted_ce(
            logits, packed.motion_targets, packed.sample_weights
        )
        sync_loss = self._sync_loss(examples, device)
        loss = motion_ce + self.sync_weight * sync_loss
        return {
            "loss": loss,
            "motion_ce": motion_ce.detach(),
            "sync_loss": sync_loss.detach(),
            "motion_acc": self._accuracy(logits, packed.motion_targets).detach(),
            "motion_tokens": (
                packed.motion_targets != IGNORE_ID
            ).sum().detach().float(),
        }

    def _sync_loss(
        self, examples: Sequence[Mapping[str, Any]], device: Any
    ) -> Tensor:
        """Align same-time speech/motion and reject deterministic time shifts."""

        losses = []
        for example in examples:
            speech = torch.as_tensor(
                example["speech_token"], device=device, dtype=torch.long
            )
            motion = torch.as_tensor(
                example["motion_token"], device=device, dtype=torch.long
            )
            length = min(speech.numel(), motion.numel())
            if length <= 5:
                continue
            speech_hidden = F.normalize(
                self.sync_speech_projection(
                    self.speech_embedding(speech[:length])
                ),
                dim=-1,
            )
            motion_hidden = F.normalize(
                self.sync_motion_projection(
                    self.motion_embedding(motion[:length])
                ),
                dim=-1,
            )
            positive = (speech_hidden * motion_hidden).sum(-1)
            for shift in (5, 12, 25):
                if shift >= length:
                    continue
                forward_negative = (
                    speech_hidden[shift:] * motion_hidden[:-shift]
                ).sum(-1)
                backward_negative = (
                    speech_hidden[:-shift] * motion_hidden[shift:]
                ).sum(-1)
                losses.append(
                    F.relu(
                        self.sync_margin
                        - positive[shift:]
                        + forward_negative
                    ).mean()
                )
                losses.append(
                    F.relu(
                        self.sync_margin
                        - positive[:-shift]
                        + backward_negative
                    ).mean()
                )
        if not losses:
            return self.motion_decoder.weight.sum() * 0.0
        return torch.stack(losses).mean()

    def _embed_events(
        self, events: Sequence[SpeechMotionEvent], device: Any
    ) -> Tensor:
        token_ids = torch.tensor(
            [[int(event.token_id) for event in events]],
            device=device,
            dtype=torch.long,
        )
        modalities = torch.tensor(
            [[int(event.modality) for event in events]],
            device=device,
            dtype=torch.long,
        )
        temporary = PackedSpeechMotionBatch(
            token_ids=token_ids,
            modalities=modalities,
            lengths=torch.tensor(
                [len(events)], device=device, dtype=torch.int32
            ),
            motion_targets=torch.full_like(token_ids, IGNORE_ID),
            sample_weights=torch.ones(1, device=device),
            tasks=["inference"],
        )
        return self._embed_packed(temporary)

    def _forward_one_step(self, embedding: Tensor, total_length: int, cache: Any):
        mask = torch.tril(
            torch.ones(
                (1, total_length, total_length),
                device=embedding.device,
                dtype=torch.bool,
            )
        )
        output = self.llm.forward_one_step(embedding, masks=mask, cache=cache)
        return output if isinstance(output, tuple) else (output, cache)

    @torch.inference_mode()
    def generate_motion_tokens(
        self,
        text_token: Tensor | Sequence[int],
        speech_token: Tensor | Sequence[int],
        temperature: float = 0.0,
        top_k: int = 1,
    ) -> Tensor:
        speech = torch.as_tensor(speech_token, dtype=torch.long).reshape(-1)
        if speech.numel() == 0 or torch.any(speech < 0) or torch.any(
            speech >= self.speech_token_size
        ):
            raise ValueError("speech_token must be non-empty CosyVoice2 tokens")
        device = self.motion_embedding.weight.device
        prefix = speech_motion_prefix_events(text_token)
        hidden, cache = self._forward_one_step(
            self._embed_events(prefix, device), len(prefix), cache=None
        )
        total_length = len(prefix)
        output: List[int] = []
        for speech_id in speech.tolist():
            total_length += 1
            hidden, cache = self._forward_one_step(
                self._embed_events(
                    [
                        SpeechMotionEvent(
                            int(speech_id), SpeechMotionModality.SPEECH
                        )
                    ],
                    device,
                ),
                total_length,
                cache,
            )
            logits = self.motion_decoder(hidden[:, -1]).squeeze(0)
            if temperature <= 0 or top_k <= 1:
                motion_id = int(logits.argmax(-1).item())
            else:
                count = min(int(top_k), logits.numel())
                values, indices = torch.topk(logits / float(temperature), count)
                chosen = torch.multinomial(values.softmax(-1), 1)
                motion_id = int(indices[chosen].item())
            output.append(motion_id)
            total_length += 1
            hidden, cache = self._forward_one_step(
                self._embed_events(
                    [
                        SpeechMotionEvent(
                            motion_id, SpeechMotionModality.MOTION
                        )
                    ],
                    device,
                ),
                total_length,
                cache,
            )
        return torch.tensor(output, device=device, dtype=torch.long)

    @torch.inference_mode()
    def iter_motion_tokens(self, **kwargs: Any) -> Iterator[int]:
        for token in self.generate_motion_tokens(**kwargs).tolist():
            yield int(token)
