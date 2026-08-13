"""Motion-tokenizer contracts for 52D facial coarse tokens."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import Tensor, nn


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MotionTokenizerContract:
    """Versioned boundary between offline motion tokenization and Stage 1."""

    backend: str
    version: str
    input_dim: int
    frame_rate: int
    vocab_size: int
    tokens_per_frame: int
    config_sha256: str
    checkpoint_sha256: str

    def __post_init__(self) -> None:
        if not self.backend or not self.version:
            raise ValueError("tokenizer backend and version must be non-empty")
        if self.input_dim not in (52, 61) or self.frame_rate != 25:
            raise ValueError(
                "Stage 1 tokenizer contract must be 52D or 61D at 25 FPS"
            )
        if self.vocab_size <= 1 or self.tokens_per_frame != 1:
            raise ValueError("tokenizer must provide one token/frame and vocab_size > 1")
        for name in ("config_sha256", "checkpoint_sha256"):
            value = getattr(self, name)
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower()):
                raise ValueError(f"{name} must be a SHA-256 hex digest")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MotionTokenizerContract":
        return cls(
            backend=str(value["backend"]),
            version=str(value["version"]),
            input_dim=int(value.get("input_dim", value.get("motion_input_dim", 0))),
            frame_rate=int(value["frame_rate"]),
            vocab_size=int(value["vocab_size"]),
            tokens_per_frame=int(
                value.get(
                    "tokens_per_frame",
                    1 if value.get("one_token_per_frame") is True else 0,
                )
            ),
            config_sha256=str(value["config_sha256"]),
            checkpoint_sha256=str(value["checkpoint_sha256"]),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "MotionTokenizerContract":
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_files(
        cls,
        *,
        backend: str,
        version: str,
        vocab_size: int,
        config_path: str | Path,
        checkpoint_path: str | Path,
        input_dim: int = 52,
    ) -> "MotionTokenizerContract":
        return cls(
            backend=backend,
            version=version,
            input_dim=int(input_dim),
            frame_rate=25,
            vocab_size=int(vocab_size),
            tokens_per_frame=1,
            config_sha256=_sha256_file(config_path),
            checkpoint_sha256=_sha256_file(checkpoint_path),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def require_compatible(self, vocab_size: int) -> None:
        if self.vocab_size != int(vocab_size):
            raise ValueError(
                f"tokenizer contract vocab_size={self.vocab_size} does not match "
                f"model vocab_size={vocab_size}"
            )


def _nested_get(value: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = value
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(dotted_key)
        current = current[part]
    return current


def _load_config(path: str | Path) -> Mapping[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("PyYAML is required to read Face_VQVAE YAML") from error
        value = yaml.safe_load(text)
    if not isinstance(value, Mapping):
        raise ValueError(f"tokenizer config must be a mapping: {path}")
    return value


def import_factory(reference: str) -> Callable[[Mapping[str, Any]], nn.Module]:
    if ":" not in reference:
        raise ValueError("model factory must use module.path:symbol syntax")
    module_name, symbol = reference.split(":", 1)
    factory = getattr(importlib.import_module(module_name), symbol)
    if not callable(factory):
        raise TypeError(f"{reference} is not callable")
    return factory


class MotionTokenizer(ABC):
    motion_input_dim = 52
    frame_rate = 25

    def __init__(
        self,
        vocab_size: int,
        contract: MotionTokenizerContract | None = None,
        motion_input_dim: int | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        if self.vocab_size <= 1:
            raise ValueError("motion tokenizer vocab_size must be greater than one")
        self.contract = contract
        if contract is not None:
            contract.require_compatible(self.vocab_size)
        self.motion_input_dim = int(
            motion_input_dim
            if motion_input_dim is not None
            else (contract.input_dim if contract is not None else 52)
        )
        if self.motion_input_dim not in (52, 61):
            raise ValueError("motion_input_dim must be 52 or 61")

    def validate_tokens(self, token: Any, expected_frames: int | None = None) -> Tensor:
        value = torch.as_tensor(token, dtype=torch.long)
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2 or value.size(1) == 0:
            raise ValueError("coarse motion tokens must be [T] or [B,T]")
        if expected_frames is not None and value.size(1) != expected_frames:
            raise ValueError(
                f"FSQ must produce one token per 25 FPS frame: "
                f"expected {expected_frames}, got {value.size(1)}"
            )
        if torch.any(value < 0) or torch.any(value >= self.vocab_size):
            raise ValueError(f"motion token is outside [0,{self.vocab_size})")
        return value

    @abstractmethod
    def encode_coarse(self, blendshape: Tensor) -> Tensor:
        """Encode normalized [B,T,input_dim] motion into one integer/frame."""


class PrecomputedMotionTokenProvider:
    """Training-only reader for tokens prepared outside the training process."""

    def __init__(self, contract: MotionTokenizerContract) -> None:
        self.contract = contract

    def load(
        self,
        value: Any,
        base_dir: str | Path,
        expected_frames: int | None = None,
        field: str = "motion_token",
    ) -> Tensor:
        if isinstance(value, torch.Tensor):
            token = value
        elif isinstance(value, (list, tuple)):
            token = torch.as_tensor(value)
        else:
            path = Path(str(value))
            path = path if path.is_absolute() else Path(base_dir) / path
            if path.suffix.lower() == ".npy":
                import numpy as np
                token = torch.from_numpy(np.load(path, allow_pickle=False))
            elif path.suffix.lower() in {".pt", ".pth"}:
                token = torch.load(path, map_location="cpu")
                if isinstance(token, Mapping):
                    token = token[field]
            elif path.suffix.lower() == ".json":
                token = torch.as_tensor(json.loads(path.read_text(encoding="utf-8")))
            else:
                raise ValueError(f"unsupported precomputed motion token file: {path}")
        validator = _ContractTokenValidator(self.contract)
        return validator.validate_tokens(token, expected_frames)


class _ContractTokenValidator(MotionTokenizer):
    def __init__(self, contract: MotionTokenizerContract) -> None:
        super().__init__(
            contract.vocab_size, contract, motion_input_dim=contract.input_dim
        )

    def encode_coarse(self, blendshape: Tensor) -> Tensor:
        raise RuntimeError("precomputed provider does not encode continuous motion")


class FaceVQVAEFSQAdapter(MotionTokenizer):
    """Strict adapter around the external Face_VQVAE FSQ encoder.

    The adapter deliberately requires the exact encode method and output key
    instead of guessing or truncating a multi-level code tensor.
    """

    def __init__(
        self,
        model: nn.Module,
        vocab_size: int,
        encode_method: str = "encode",
        output_key: str | None = "indices",
        output_index: int | None = None,
        contract: MotionTokenizerContract | None = None,
    ) -> None:
        super().__init__(vocab_size, contract)
        if not hasattr(model, encode_method):
            raise AttributeError(f"Face_VQVAE model has no {encode_method!r} method")
        self.model = model.eval()
        self.encode_method = encode_method
        self.output_key = output_key
        self.output_index = output_index
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @property
    def device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    def _select_output(self, output: Any) -> Any:
        if isinstance(output, Mapping):
            if not self.output_key or self.output_key not in output:
                raise ValueError(
                    f"FSQ output is a mapping; configured key {self.output_key!r} is absent"
                )
            return output[self.output_key]
        if isinstance(output, (tuple, list)):
            if self.output_index is None:
                raise ValueError("FSQ returned multiple outputs; configure output_index")
            return output[self.output_index]
        return output

    @torch.inference_mode()
    def encode_coarse(self, blendshape: Tensor) -> Tensor:
        value = torch.as_tensor(blendshape, dtype=torch.float32)
        if value.ndim == 2:
            value = value.unsqueeze(0)
        if value.ndim != 3 or value.size(-1) != self.motion_input_dim:
            raise ValueError("Face_VQVAE input must be [B,T,52]")
        if not torch.isfinite(value).all() or value.min() < -1e-4 or value.max() > 1.0001:
            raise ValueError("52D blendshape input must be finite and normalized to [0,1]")
        method = getattr(self.model, self.encode_method)
        output = self._select_output(method(value.to(self.device)))
        token = torch.as_tensor(output, device=self.device)
        if token.ndim == 3 and token.size(-1) == 1:
            token = token.squeeze(-1)
        return self.validate_tokens(token, expected_frames=value.size(1))

    @classmethod
    def from_paths(
        cls,
        config_path: str | Path,
        checkpoint_path: str | Path,
        model_factory: str | Callable[[Mapping[str, Any]], nn.Module],
        vocab_size: int | None = None,
        vocab_size_key: str | None = None,
        state_dict_key: str = "model",
        encode_method: str = "encode",
        output_key: str | None = "indices",
        output_index: int | None = None,
        device: str | torch.device = "cpu",
        version: str = "unversioned",
    ) -> "FaceVQVAEFSQAdapter":
        config = _load_config(config_path)
        factory = import_factory(model_factory) if isinstance(model_factory, str) else model_factory
        model = factory(config)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint
        if isinstance(checkpoint, Mapping) and state_dict_key in checkpoint:
            state = checkpoint[state_dict_key]
        if not isinstance(state, Mapping):
            raise ValueError("Face_VQVAE checkpoint does not contain a state dict")
        model.load_state_dict(state, strict=True)
        if vocab_size is None and vocab_size_key:
            vocab_size = int(_nested_get(config, vocab_size_key))
        if vocab_size is None:
            for name in ("vocab_size", "codebook_size", "num_embeddings"):
                if hasattr(model, name):
                    vocab_size = int(getattr(model, name))
                    break
        if vocab_size is None:
            raise ValueError(
                "cannot determine FSQ vocabulary; set vocab_size or vocab_size_key"
            )
        contract = MotionTokenizerContract.from_files(
            backend="FaceVQVAEFSQAdapter",
            version=version,
            vocab_size=vocab_size,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_dim=52,
        )
        return cls(
            model.to(device), vocab_size, encode_method, output_key, output_index,
            contract,
        )


class CausalFSQMotionTokenizerAdapter(MotionTokenizer):
    """Adapter for the existing causal FSQ tokenizer used by EmoVoice.

    Unlike :class:`FaceVQVAEFSQAdapter`, this adapter supports the server's
    current 61D tokenizer and exposes both token extraction and reconstruction.
    The wrapped tokenizer remains frozen and is never registered in the
    speech-to-motion optimizer or its checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        vocab_size: int,
        input_dim: int,
        encode_method: str = "get_codes",
        decode_method: str = "decode_from_indices",
        contract: MotionTokenizerContract | None = None,
    ) -> None:
        super().__init__(
            vocab_size, contract, motion_input_dim=int(input_dim)
        )
        for method in (encode_method, decode_method):
            if not hasattr(model, method):
                raise AttributeError(f"causal FSQ model has no {method!r} method")
        self.model = model.eval()
        self.encode_method = encode_method
        self.decode_method = decode_method
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @property
    def device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    @torch.inference_mode()
    def encode_coarse(self, motion: Tensor) -> Tensor:
        value = torch.as_tensor(motion, dtype=torch.float32)
        if value.ndim == 2:
            value = value.unsqueeze(0)
        if value.ndim != 3 or value.size(-1) != self.motion_input_dim:
            raise ValueError(
                f"causal FSQ input must be [B,T,{self.motion_input_dim}]"
            )
        if not torch.isfinite(value).all():
            raise ValueError("motion input must be finite")
        token = getattr(self.model, self.encode_method)(value.to(self.device))
        if isinstance(token, Mapping):
            if "indices" not in token:
                raise ValueError("FSQ mapping output has no 'indices' field")
            token = token["indices"]
        token = torch.as_tensor(token, device=self.device)
        if token.ndim == 3 and token.size(-1) == 1:
            token = token.squeeze(-1)
        return self.validate_tokens(token, expected_frames=value.size(1))

    @torch.inference_mode()
    def decode_tokens(self, token: Tensor) -> Tensor:
        value = self.validate_tokens(token).to(self.device)
        decoded = getattr(self.model, self.decode_method)(value)
        if isinstance(decoded, Mapping):
            for name in ("reconstruction", "motion"):
                if name in decoded:
                    decoded = decoded[name]
                    break
        decoded = torch.as_tensor(decoded, device=self.device)
        if decoded.ndim != 3 or decoded.size(-1) != self.motion_input_dim:
            raise ValueError(
                "motion tokenizer decoder must return "
                f"[B,T,{self.motion_input_dim}]"
            )
        if decoded.size(1) != value.size(1) or not torch.isfinite(decoded).all():
            raise ValueError("decoded motion has invalid length or non-finite values")
        return decoded

    @classmethod
    def from_paths(
        cls,
        config_path: str | Path,
        checkpoint_path: str | Path,
        model_factory: str | Callable[[Mapping[str, Any]], nn.Module],
        input_dim: int,
        state_dict_key: str = "model",
        encode_method: str = "get_codes",
        decode_method: str = "decode_from_indices",
        device: str | torch.device = "cpu",
        version: str = "unversioned",
    ) -> "CausalFSQMotionTokenizerAdapter":
        config = _load_config(config_path)
        factory = (
            import_factory(model_factory)
            if isinstance(model_factory, str)
            else model_factory
        )
        model = factory(config)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        state = checkpoint
        if isinstance(checkpoint, Mapping) and state_dict_key in checkpoint:
            state = checkpoint[state_dict_key]
        if not isinstance(state, Mapping):
            raise ValueError("causal FSQ checkpoint has no state dict")
        model.load_state_dict(state, strict=True)
        vocab_size = getattr(model, "codebook_size", None)
        if vocab_size is None and hasattr(model, "quantizer"):
            vocab_size = getattr(model.quantizer, "codebook_size", None)
        if vocab_size is None:
            raise ValueError("causal FSQ model does not expose codebook_size")
        contract = MotionTokenizerContract.from_files(
            backend="CausalFSQMotionTokenizerAdapter",
            version=version,
            vocab_size=int(vocab_size),
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_dim=int(input_dim),
        )
        return cls(
            model.to(device),
            int(vocab_size),
            int(input_dim),
            encode_method,
            decode_method,
            contract,
        )
class CausalRVQMotionTokenizer(MotionTokenizer):
    """Optional adapter for the local causal RVQ experimental fallback."""

    def __init__(self, codec: nn.Module) -> None:
        if not hasattr(codec, "encode_tokens") or not hasattr(codec, "codebook_size"):
            raise TypeError("codec must expose encode_tokens and codebook_size")
        super().__init__(int(codec.codebook_size))
        self.codec = codec.eval()

    @torch.inference_mode()
    def encode_coarse(self, blendshape: Tensor) -> Tensor:
        if getattr(self.codec, "motion_dim", None) != 52:
            raise ValueError("fallback RVQ codec must be trained on 52D blendshapes")
        value = torch.as_tensor(blendshape, dtype=torch.float32)
        if value.ndim == 2:
            value = value.unsqueeze(0)
        parameter = next(self.codec.parameters())
        token = self.codec.encode_tokens(value.to(parameter.device))
        return self.validate_tokens(token, expected_frames=value.size(1))
