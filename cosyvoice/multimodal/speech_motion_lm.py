"""CosyVoice2 Qwen backbone for block-autoregressive 52D motion tokens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from cosyvoice.multimodal.lora import LoRALinear, inject_lora
from cosyvoice.multimodal.speech_motion_sequence import (
    MOTION_DIM,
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
    """Predict three 25 Hz FSQ motion IDs from a three-frame audio block.

    CosyVoice speech IDs, frozen HuBERT features, prosody, and full-text
    semantics are fused as observed conditions.  Motion IDs have a separate
    embedding/head and are never passed to the CosyVoice speech head.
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
        block_size: int = 3,
        hubert_dim: int = 768,
        prosody_dim: int = 4,
        sync_dim: int = 128,
        sync_weight: float = 0.05,
        sync_temperature: float = 0.07,
        continuous_weight: float = 0.5,
        velocity_weight: float = 0.25,
        acceleration_weight: float = 0.1,
        text_dropout: float = 0.3,
        history_motion_dropout: float = 0.0,
        predicted_history_start_epoch: int = 16,
        predicted_history_max_probability: float = 0.2,
        predicted_history_full_epoch: int = 20,
        token_stats_path: str = "",
        new_module_lr: float = 1e-4,
        lora_lr: float = 1e-5,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        enable_lora: bool = True,
        **_: Any,
    ) -> None:
        super().__init__()
        if int(block_size) != 3:
            raise ValueError("Stage 1 requires block_size=3 for 80 ms lookahead")
        if int(prosody_dim) != 4:
            raise ValueError("prosody_dim must be 4: logF0, RMS, voiced, delta-RMS")
        self.llm_input_size = int(llm_input_size)
        self.llm_output_size = int(llm_output_size)
        self.speech_token_size = int(speech_token_size)
        self.motion_vocab_size = int(motion_vocab_size)
        self.block_size = int(block_size)
        self.hubert_dim = int(hubert_dim)
        self.prosody_dim = int(prosody_dim)
        self.stage1_warmup_epochs = int(stage1_warmup_epochs)
        self.sync_weight = float(sync_weight)
        self.sync_temperature = float(sync_temperature)
        self.continuous_weight = float(continuous_weight)
        self.velocity_weight = float(velocity_weight)
        self.acceleration_weight = float(acceleration_weight)
        self.text_dropout = float(text_dropout)
        self.history_motion_dropout = float(history_motion_dropout)
        self.predicted_history_start_epoch = int(predicted_history_start_epoch)
        self.predicted_history_max_probability = float(predicted_history_max_probability)
        self.predicted_history_full_epoch = int(predicted_history_full_epoch)
        for name, value in (
            ("text_dropout", self.text_dropout),
            ("history_motion_dropout", self.history_motion_dropout),
            ("predicted_history_max_probability", self.predicted_history_max_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        if self.motion_vocab_size <= 1:
            raise ValueError("motion_vocab_size must be greater than one")
        self.new_module_lr = float(new_module_lr)
        self.lora_lr = float(lora_lr)
        self.current_epoch = 0
        self._warmup = True

        # Official CosyVoice2 checkpoint-facing modules and shapes.
        self.sos = 0
        self.task_id = 1
        self.eos_token = self.speech_token_size
        self.fill_token = self.speech_token_size + 2
        self.llm_embedding = nn.Embedding(2, self.llm_input_size)
        self.llm = llm
        self.llm_decoder = nn.Linear(self.llm_output_size, self.speech_token_size + 3)
        self.speech_embedding = nn.Embedding(self.speech_token_size + 3, self.llm_input_size)
        self.stop_token_ids = [self.speech_token_size + index for index in range(3)]
        self.sampling = sampling

        self.motion_mask_token = self.motion_vocab_size
        self.motion_embedding = nn.Embedding(self.motion_vocab_size + 1, self.llm_input_size)
        self.motion_decoder = nn.Linear(self.llm_output_size, self.motion_vocab_size)
        self.motion_query_embedding = nn.Embedding(self.block_size, self.llm_input_size)
        self.control_embedding = nn.Embedding(control_vocab_size, self.llm_input_size)
        self.modality_embedding = nn.Embedding(len(SpeechMotionModality), self.llm_input_size)
        self.hubert_projection = nn.Linear(self.hubert_dim, self.llm_input_size)
        self.prosody_projection = nn.Linear(self.prosody_dim, self.llm_input_size)
        self.text_semantic_projection = nn.Linear(self.llm_input_size, self.llm_input_size)
        self.semantic_gate = nn.Linear(self.hubert_dim + self.prosody_dim, self.llm_input_size)
        self.continuous_decoder = nn.Linear(self.llm_output_size, MOTION_DIM)
        self.sync_audio_projection = nn.Linear(self.hubert_dim + self.prosody_dim, sync_dim)
        self.sync_motion_projection = nn.Linear(self.llm_output_size, sync_dim)
        nn.init.zeros_(self.modality_embedding.weight)
        nn.init.zeros_(self.continuous_decoder.weight)
        nn.init.zeros_(self.continuous_decoder.bias)

        channel_weights = torch.ones(MOTION_DIM)
        # Standard ARKit order: jaw/mouth channels occupy indices 17 and 23:50.
        channel_weights[17] = 2.0
        channel_weights[23:50] = 2.0
        self.register_buffer("continuous_channel_weights", channel_weights, persistent=True)
        self.register_buffer(
            "motion_class_weights",
            self._load_class_weights(token_stats_path),
            persistent=True,
        )

        self.lora_modules = (
            inject_lora(self.llm, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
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

    def _load_class_weights(self, token_stats_path: str) -> Tensor:
        weights = torch.ones(self.motion_vocab_size, dtype=torch.float32)
        if not token_stats_path:
            return weights
        path = Path(token_stats_path)
        if not path.is_file():
            raise FileNotFoundError(f"motion token statistics do not exist: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
        counts = value.get("train", {}).get("motion_token_counts")
        if not isinstance(counts, list) or len(counts) != self.motion_vocab_size:
            raise ValueError("token_stats train.motion_token_counts must match motion_vocab_size")
        frequency = torch.tensor(counts, dtype=torch.float32).clamp_min(1.0)
        nonzero = frequency[frequency > 0]
        median = nonzero.median()
        return (median / frequency).pow(0.25).clamp_(0.5, 2.0)

    def _new_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.motion_embedding,
            self.motion_decoder,
            self.motion_query_embedding,
            self.control_embedding,
            self.modality_embedding,
            self.hubert_projection,
            self.prosody_projection,
            self.text_semantic_projection,
            self.semantic_gate,
            self.continuous_decoder,
            self.sync_audio_projection,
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
        self._warmup = False
        self._set_lora_active(True)

    def predicted_history_probability(self) -> float:
        if self.current_epoch < self.predicted_history_start_epoch:
            return 0.0
        span = max(1, self.predicted_history_full_epoch - self.predicted_history_start_epoch)
        fraction = min(1.0, (self.current_epoch - self.predicted_history_start_epoch + 1) / span)
        return fraction * self.predicted_history_max_probability

    def parameter_groups(self) -> List[Dict[str, Any]]:
        seen: set[int] = set()

        def unique(parameters: Iterable[nn.Parameter]) -> List[nn.Parameter]:
            result = []
            for parameter in parameters:
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter))
                    result.append(parameter)
            return result

        new_parameters = unique(parameter for module in self._new_modules() for parameter in module.parameters())
        lora_parameters = unique(
            parameter
            for module in self.modules()
            if isinstance(module, LoRALinear)
            for parameter in (module.lora_a.weight, module.lora_b.weight)
        )
        groups: List[Dict[str, Any]] = []
        if new_parameters:
            groups.append({"params": new_parameters, "lr": self.new_module_lr, "name": "motion_modules"})
        if lora_parameters:
            groups.append({"params": lora_parameters, "lr": self.lora_lr, "name": "lora"})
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
                raise RuntimeError(f"checkpoint is not a complete CosyVoice2 Qwen2LM state; missing {missing}")
            incompatible = {
                key: (tuple(remapped[key].shape), tuple(shape))
                for key, shape in expected.items()
                if tuple(remapped[key].shape) != tuple(shape)
            }
            if incompatible:
                raise RuntimeError(f"checkpoint speech layers do not match CosyVoice2: {incompatible}")
        # Migrate the pre-blockwise 5-row modality table without losing trained rows.
        old_key = "modality_embedding.weight"
        if old_key in remapped and tuple(remapped[old_key].shape) != tuple(self.modality_embedding.weight.shape):
            old = remapped[old_key]
            if old.ndim == 2 and old.size(0) == 5 and old.size(1) == self.llm_input_size:
                migrated = self.modality_embedding.weight.detach().clone()
                migrated[:4] = old[:4]
                migrated[int(SpeechMotionModality.PAD)] = old[4]
                remapped[old_key] = migrated
            elif strict:
                raise RuntimeError("checkpoint modality embedding is incompatible")
            else:
                remapped.pop(old_key)
        # Old static sync heads are intentionally retired.
        retiring_static_sync = any(key.startswith("sync_speech_projection.") for key in remapped)
        for key in list(remapped):
            if key.startswith("sync_speech_projection.") or (
                retiring_static_sync and key.startswith("sync_motion_projection.")
            ):
                remapped.pop(key)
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
        raise AttributeError("Qwen2 backbone must expose model.model.embed_tokens or embed_tokens")

    def _semantic_vectors(self, ids: Tensor, modalities: Tensor) -> Tensor:
        result = torch.zeros(ids.size(0), self.llm_input_size, device=ids.device, dtype=self.speech_embedding.weight.dtype)
        for row in range(ids.size(0)):
            mask = modalities[row] == int(SpeechMotionModality.TEXT)
            if torch.any(mask):
                result[row] = self._text_embedding(ids[row, mask]).mean(0)
        return result

    def _embed_components(
        self,
        ids: Tensor,
        modalities: Tensor,
        frame_indices: Tensor,
        hubert_features: Tensor,
        prosody_features: Tensor,
        semantic_override: Optional[Tensor] = None,
    ) -> Tensor:
        output = torch.zeros(
            ids.size(0), ids.size(1), self.llm_input_size,
            device=ids.device, dtype=self.speech_embedding.weight.dtype,
        )
        text_mask = modalities == int(SpeechMotionModality.TEXT)
        speech_mask = modalities == int(SpeechMotionModality.SPEECH)
        motion_mask = modalities == int(SpeechMotionModality.MOTION)
        query_mask = modalities == int(SpeechMotionModality.QUERY)
        control_mask = modalities == int(SpeechMotionModality.CONTROL)
        semantic = semantic_override if semantic_override is not None else self._semantic_vectors(ids, modalities)
        drop_text = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
        if self.training and self.text_dropout > 0:
            drop_text = torch.rand(ids.size(0), device=ids.device) < self.text_dropout
            semantic = semantic.masked_fill(drop_text.unsqueeze(1), 0.0)
        if torch.any(text_mask):
            output[text_mask] = self._text_embedding(ids[text_mask])
            for row in torch.nonzero(drop_text, as_tuple=False).flatten().tolist():
                output[row, text_mask[row]] = 0.0
        if torch.any(speech_mask):
            output[speech_mask] = self.speech_embedding(ids[speech_mask])
            rows, positions = torch.nonzero(speech_mask, as_tuple=True)
            frames = frame_indices[rows, positions]
            hubert = hubert_features[rows, frames].to(output.dtype)
            prosody = prosody_features[rows, frames].to(output.dtype)
            audio = self.hubert_projection(hubert) + self.prosody_projection(prosody)
            gate = torch.sigmoid(self.semantic_gate(torch.cat([hubert, prosody], dim=-1)))
            audio = audio + gate * self.text_semantic_projection(semantic[rows])
            output[rows, positions] += audio
        if torch.any(motion_mask):
            motion_ids = ids[motion_mask]
            if self.training and self.history_motion_dropout > 0:
                drop = torch.rand(motion_ids.shape, device=motion_ids.device) < self.history_motion_dropout
                motion_ids = motion_ids.masked_fill(drop, self.motion_mask_token)
            output[motion_mask] = self.motion_embedding(motion_ids)
        if torch.any(query_mask):
            output[query_mask] = self.motion_query_embedding(ids[query_mask])
        if torch.any(control_mask):
            bos = control_mask & (ids == int(SpeechMotionControl.BOS))
            task = control_mask & (ids == int(SpeechMotionControl.TASK))
            if torch.any(bos):
                output[bos] = self.llm_embedding.weight[self.sos]
            if torch.any(task):
                output[task] = self.llm_embedding.weight[self.task_id]
        output = output + self.modality_embedding(modalities.clamp_max(len(SpeechMotionModality) - 1))
        return output.masked_fill((modalities == int(SpeechMotionModality.PAD)).unsqueeze(-1), 0.0)

    def _embed_packed(self, packed: PackedSpeechMotionBatch) -> Tensor:
        return self._embed_components(
            packed.token_ids, packed.modalities, packed.frame_indices,
            packed.hubert_features, packed.prosody_features,
        )

    def _forward_backbone(self, packed: PackedSpeechMotionBatch) -> Tensor:
        hidden = self.llm(self._embed_packed(packed), packed.lengths)
        return hidden[0] if isinstance(hidden, tuple) else hidden

    def _apply_predicted_history(self, packed: PackedSpeechMotionBatch, logits: Tensor) -> PackedSpeechMotionBatch:
        probability = self.predicted_history_probability()
        if probability <= 0:
            return packed
        result = packed.token_ids.clone()
        predicted = logits.argmax(-1)
        for row in range(result.size(0)):
            queries = torch.nonzero(
                packed.motion_targets[row] != IGNORE_ID, as_tuple=False
            ).flatten()
            histories = torch.nonzero(
                (packed.modalities[row] == int(SpeechMotionModality.MOTION))
                & (packed.frame_indices[row] >= 0), as_tuple=False
            ).flatten()
            count = min(queries.numel(), histories.numel())
            for start in range(0, count, self.block_size):
                end = min(start + self.block_size, count)
                if torch.rand((), device=result.device) < probability:
                    result[row, histories[start:end]] = predicted[row, queries[start:end]]
        return PackedSpeechMotionBatch(
            token_ids=result,
            modalities=packed.modalities,
            lengths=packed.lengths,
            motion_targets=packed.motion_targets,
            frame_indices=packed.frame_indices,
            motion_values=packed.motion_values,
            hubert_features=packed.hubert_features,
            prosody_features=packed.prosody_features,
            sample_weights=packed.sample_weights,
            tasks=packed.tasks,
        )

    def _weighted_ce(self, logits: Tensor, targets: Tensor, sample_weights: Tensor) -> Tensor:
        token_loss = F.cross_entropy(
            logits.transpose(1, 2), targets, weight=self.motion_class_weights.to(logits.dtype),
            ignore_index=IGNORE_ID, reduction="none",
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
        return (logits.argmax(-1)[valid] == targets[valid]).float().mean()

    def _continuous_losses(self, prediction: Tensor, packed: PackedSpeechMotionBatch) -> tuple[Tensor, Tensor, Tensor]:
        huber_terms, velocity_terms, acceleration_terms = [], [], []
        for row in range(prediction.size(0)):
            query = packed.motion_targets[row] != IGNORE_ID
            frames = packed.frame_indices[row, query]
            current = prediction[row, query]
            target = packed.motion_values[row, frames].to(current.dtype)
            channel = self.continuous_channel_weights.to(current.dtype)
            huber_terms.append((F.smooth_l1_loss(current, target, reduction="none") * channel).mean())
            if current.size(0) > 1:
                velocity_terms.append(F.l1_loss(current[1:] - current[:-1], target[1:] - target[:-1]))
            if current.size(0) > 2:
                acceleration_terms.append(
                    F.l1_loss(
                        current[2:] - 2 * current[1:-1] + current[:-2],
                        target[2:] - 2 * target[1:-1] + target[:-2],
                    )
                )
        zero = prediction.sum() * 0.0
        return (
            torch.stack(huber_terms).mean() if huber_terms else zero,
            torch.stack(velocity_terms).mean() if velocity_terms else zero,
            torch.stack(acceleration_terms).mean() if acceleration_terms else zero,
        )

    def _contextual_sync_loss(self, hidden: Tensor, packed: PackedSpeechMotionBatch) -> Tensor:
        query = packed.motion_targets != IGNORE_ID
        rows, positions = torch.nonzero(query, as_tuple=True)
        if rows.numel() < 2:
            return hidden.sum() * 0.0
        frames = packed.frame_indices[rows, positions]
        audio = torch.cat(
            [packed.hubert_features[rows, frames], packed.prosody_features[rows, frames]], dim=-1
        ).to(hidden.dtype)
        audio = F.normalize(self.sync_audio_projection(audio), dim=-1)
        motion = F.normalize(self.sync_motion_projection(hidden[rows, positions]), dim=-1)
        if audio.size(0) > 2048:
            index = torch.linspace(0, audio.size(0) - 1, 2048, device=audio.device).long()
            audio, motion = audio[index], motion[index]
        similarity = motion @ audio.transpose(0, 1) / self.sync_temperature
        labels = torch.arange(similarity.size(0), device=similarity.device)
        return 0.5 * (F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.t(), labels))

    def forward(self, batch: Mapping[str, Any], device: Any) -> Dict[str, Tensor]:
        examples = batch.get("examples")
        if not isinstance(examples, Sequence) or not examples:
            raise ValueError("speech-motion batch must contain examples")
        packed = pack_speech_motion_examples(
            examples, self.motion_vocab_size, block_size=self.block_size, hubert_dim=self.hubert_dim
        ).to(device)
        if self.training and self.predicted_history_probability() > 0:
            with torch.no_grad():
                teacher_hidden = self._forward_backbone(packed)
                teacher_logits = self.motion_decoder(teacher_hidden)
            packed = self._apply_predicted_history(packed, teacher_logits)
        hidden = self._forward_backbone(packed)
        logits = self.motion_decoder(hidden)
        continuous = self.continuous_decoder(hidden)
        motion_ce = self._weighted_ce(logits, packed.motion_targets, packed.sample_weights)
        continuous_loss, velocity_loss, acceleration_loss = self._continuous_losses(continuous, packed)
        sync_loss = self._contextual_sync_loss(hidden, packed)
        loss = (
            motion_ce
            + self.continuous_weight * continuous_loss
            + self.velocity_weight * velocity_loss
            + self.acceleration_weight * acceleration_loss
            + self.sync_weight * sync_loss
        )
        return {
            "loss": loss,
            "motion_ce": motion_ce.detach(),
            "continuous_loss": continuous_loss.detach(),
            "velocity_loss": velocity_loss.detach(),
            "acceleration_loss": acceleration_loss.detach(),
            "sync_loss": sync_loss.detach(),
            "motion_acc": self._accuracy(logits, packed.motion_targets).detach(),
            "motion_tokens": (packed.motion_targets != IGNORE_ID).sum().detach().float(),
            "predicted_history_probability": logits.new_tensor(self.predicted_history_probability()),
        }

    def _embed_events(
        self,
        events: Sequence[SpeechMotionEvent],
        device: Any,
        hubert: Optional[Tensor] = None,
        prosody: Optional[Tensor] = None,
        semantic: Optional[Tensor] = None,
    ) -> Tensor:
        ids = torch.tensor([[int(event.token_id) for event in events]], device=device, dtype=torch.long)
        modalities = torch.tensor([[int(event.modality) for event in events]], device=device, dtype=torch.long)
        frame_indices = torch.tensor([[int(event.frame_index) for event in events]], device=device, dtype=torch.long)
        maximum = max([event.frame_index for event in events] + [-1]) + 1
        hubert = torch.zeros(maximum, self.hubert_dim, device=device) if hubert is None else hubert.to(device)
        prosody = torch.zeros(maximum, self.prosody_dim, device=device) if prosody is None else prosody.to(device)
        return self._embed_components(
            ids, modalities, frame_indices, hubert.unsqueeze(0), prosody.unsqueeze(0), semantic
        )

    def _forward_one_step(self, embedding: Tensor, total_length: int, cache: Any):
        mask = torch.tril(torch.ones((1, total_length, total_length), device=embedding.device, dtype=torch.bool))
        output = self.llm.forward_one_step(embedding, masks=mask, cache=cache)
        return output if isinstance(output, tuple) else (output, cache)

    @staticmethod
    def _sample(logits: Tensor, temperature: float, top_k: int) -> Tensor:
        if temperature <= 0 or top_k <= 1:
            return logits.argmax(-1)
        count = min(int(top_k), logits.size(-1))
        values, indices = torch.topk(logits / float(temperature), count, dim=-1)
        chosen = torch.multinomial(values.softmax(-1), 1)
        return indices.gather(-1, chosen).squeeze(-1)

    @torch.inference_mode()
    def generate_motion_tokens(
        self,
        text_token: Tensor | Sequence[int],
        speech_token: Tensor | Sequence[int],
        hubert_feature: Optional[Tensor] = None,
        prosody: Optional[Tensor] = None,
        temperature: float = 0.0,
        top_k: int = 1,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        speech = torch.as_tensor(speech_token, dtype=torch.long).reshape(-1)
        if speech.numel() == 0 or torch.any(speech < 0) or torch.any(speech >= self.speech_token_size):
            raise ValueError("speech_token must be non-empty CosyVoice2 tokens")
        device = self.motion_embedding.weight.device
        hubert = torch.zeros(speech.numel(), self.hubert_dim, device=device) if hubert_feature is None else torch.as_tensor(hubert_feature, device=device, dtype=torch.float32)
        prosody_value = torch.zeros(speech.numel(), self.prosody_dim, device=device) if prosody is None else torch.as_tensor(prosody, device=device, dtype=torch.float32)
        if hubert.shape != (speech.numel(), self.hubert_dim):
            raise ValueError(f"hubert_feature must be [{speech.numel()},{self.hubert_dim}]")
        if prosody_value.shape != (speech.numel(), self.prosody_dim):
            raise ValueError(f"prosody must be [{speech.numel()},{self.prosody_dim}]")
        prefix = speech_motion_prefix_events(text_token)
        semantic = self._semantic_vectors(
            torch.tensor([[event.token_id for event in prefix]], device=device),
            torch.tensor([[int(event.modality) for event in prefix]], device=device),
        )
        hidden, cache = self._forward_one_step(self._embed_events(prefix, device, semantic=semantic), len(prefix), None)
        total_length = len(prefix)
        output: List[Tensor] = []
        output_hidden: List[Tensor] = []
        for start in range(0, speech.numel(), self.block_size):
            end = min(start + self.block_size, speech.numel())
            count = end - start
            events = [
                SpeechMotionEvent(int(speech[index]), SpeechMotionModality.SPEECH, index - start)
                for index in range(start, end)
            ]
            events.extend(
                SpeechMotionEvent(slot, SpeechMotionModality.QUERY, slot)
                for slot in range(count)
            )
            block_embedding = self._embed_events(
                events, device, hubert[start:end], prosody_value[start:end], semantic
            )
            total_length += len(events)
            hidden, cache = self._forward_one_step(block_embedding, total_length, cache)
            query_hidden = hidden[:, -count:]
            predicted = self._sample(self.motion_decoder(query_hidden).squeeze(0), temperature, top_k)
            output.append(predicted)
            output_hidden.append(query_hidden.squeeze(0))
            history = [SpeechMotionEvent(int(token), SpeechMotionModality.MOTION, slot) for slot, token in enumerate(predicted.tolist())]
            total_length += len(history)
            hidden, cache = self._forward_one_step(self._embed_events(history, device, semantic=semantic), total_length, cache)
        tokens = torch.cat(output)
        hidden_states = torch.cat(output_hidden)
        return (tokens, hidden_states) if return_hidden else tokens

    @torch.inference_mode()
    def iter_motion_tokens(self, **kwargs: Any) -> Iterator[int]:
        result = self.generate_motion_tokens(**kwargs)
        tokens = result[0] if isinstance(result, tuple) else result
        for token in tokens.tolist():
            yield int(token)
