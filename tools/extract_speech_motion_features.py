"""Cache frozen HuBERT, prosody, and canonical 52D motion at 25 Hz."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from cosyvoice.multimodal.speech_motion_processor import _load_float_matrix


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def interpolate_frames(value: torch.Tensor, frames: int) -> torch.Tensor:
    if value.ndim != 2:
        raise ValueError("feature must be [T,C]")
    if value.size(0) == frames:
        return value
    return F.interpolate(
        value.transpose(0, 1).unsqueeze(0), size=frames, mode="linear", align_corners=False
    ).squeeze(0).transpose(0, 1)


def extract_prosody(waveform: torch.Tensor, frames: int) -> np.ndarray:
    # Torch-only extraction is substantially faster than running pyin on every
    # utterance in the 38-hour corpus.  Voicing is a confidence-like binary
    # gate derived from local RMS; unvoiced F0 is explicitly zeroed.
    waveform = waveform.float().cpu()
    rms = F.avg_pool1d(
        waveform.square().unsqueeze(0), kernel_size=640, stride=640, ceil_mode=True
    ).sqrt().squeeze(0).transpose(0, 1)
    pitch = torchaudio.functional.detect_pitch_frequency(
        waveform,
        sample_rate=16000,
        frame_time=0.04,
        win_length=7,
        freq_low=50,
        freq_high=500,
    ).transpose(0, 1)
    rms = interpolate_frames(rms, frames).squeeze(-1)
    pitch = interpolate_frames(pitch, frames).squeeze(-1)
    threshold = torch.maximum(rms.median() * 0.1, rms.new_tensor(1e-4))
    voiced = (rms > threshold).float()
    log_f0 = torch.log1p(pitch.clamp_min(0.0)) * voiced
    log_rms = torch.log1p(rms.clamp_min(0.0))
    delta_rms = torch.diff(log_rms, prepend=log_rms[:1])
    return torch.stack([log_f0, log_rms, voiced, delta_rms], dim=-1).numpy().astype(np.float32)


def batches(values: List[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--hubert-backend", choices=["torchaudio", "transformers"], default="torchaudio")
    parser.add_argument("--hubert-model", default="facebook/hubert-base-ls960")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    feature_dir = Path(args.feature_dir).resolve()
    feature_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    extractor = None
    if args.hubert_backend == "torchaudio":
        hubert = torchaudio.pipelines.HUBERT_BASE.get_model().to(device).eval()
        hubert_name = "torchaudio.pipelines.HUBERT_BASE"
    else:
        from transformers import AutoFeatureExtractor, HubertModel
        extractor = AutoFeatureExtractor.from_pretrained(args.hubert_model)
        hubert = HubertModel.from_pretrained(args.hubert_model).to(device).eval()
        hubert_name = args.hubert_model
    for parameter in hubert.parameters():
        parameter.requires_grad = False

    records = read_jsonl(source)
    if args.limit > 0:
        records = records[: args.limit]
    completed: List[Dict[str, Any]] = []
    report = []
    for group in batches(records, args.batch_size):
        waveforms, lengths, paths = [], [], []
        for record in group:
            audio_path = Path(str(record["audio"]))
            if not audio_path.is_absolute():
                audio_path = (source.parent / audio_path).resolve()
            waveform, sample_rate = torchaudio.load(audio_path, backend="soundfile")
            waveform = waveform.mean(0, keepdim=True)
            if sample_rate != 16000:
                waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
            motion_tokens = np.load(Path(str(record["motion_token"])), allow_pickle=False).reshape(-1)
            waveforms.append(waveform.squeeze(0).numpy())
            lengths.append(int(motion_tokens.size))
            paths.append(audio_path)
        if args.hubert_backend == "torchaudio":
            sample_lengths = torch.tensor([len(value) for value in waveforms], device=device)
            input_values = torch.nn.utils.rnn.pad_sequence(
                [torch.from_numpy(value) for value in waveforms], batch_first=True
            ).to(device)
            with torch.inference_mode():
                feature_layers, feature_lengths = hubert.extract_features(input_values, sample_lengths)
                hidden = feature_layers[-1].cpu()
                feature_lengths = feature_lengths.cpu()
        else:
            inputs = extractor(waveforms, sampling_rate=16000, padding=True, return_tensors="pt")
            with torch.inference_mode():
                hidden = hubert(
                    inputs.input_values.to(device),
                    attention_mask=inputs.get("attention_mask", None).to(device)
                    if inputs.get("attention_mask", None) is not None
                    else None,
                ).last_hidden_state.cpu()
            feature_lengths = torch.tensor(
                [max(1, int(round(hidden.size(1) * len(value) / inputs.input_values.size(1)))) for value in waveforms]
            )
        for index, record in enumerate(group):
            record = dict(record)
            frames = lengths[index]
            record_id = str(record.get("id", f"row-{len(completed)}"))
            digest = hashlib.sha1(record_id.encode("utf-8")).hexdigest()[:16]
            hubert_path = feature_dir / f"{digest}.hubert.npy"
            prosody_path = feature_dir / f"{digest}.prosody.npy"
            motion_path = feature_dir / f"{digest}.motion52.npy"
            valid_hubert_frames = max(1, int(feature_lengths[index]))
            hubert_value = interpolate_frames(hidden[index, :valid_hubert_frames].float(), frames)
            waveform = torch.from_numpy(waveforms[index]).unsqueeze(0)
            prosody_value = extract_prosody(waveform, frames)
            raw_motion = _load_float_matrix(record["motion"], source.parent, "motion")
            if raw_motion.shape[1] < 52:
                raise ValueError(f"{record_id} motion has fewer than 52 channels")
            if abs(raw_motion.shape[0] - frames) > 1:
                raise ValueError(f"{record_id} motion/audio differ by more than one frame")
            common = min(frames, raw_motion.shape[0])
            if common != frames:
                hubert_value = hubert_value[:common]
                prosody_value = prosody_value[:common]
                token = np.load(Path(str(record["motion_token"])), allow_pickle=False).reshape(-1)[:common]
                speech = np.load(Path(str(record["speech_token"])), allow_pickle=False).reshape(-1)[:common]
                aligned_motion_token = feature_dir / f"{digest}.motion_token.npy"
                aligned_speech_token = feature_dir / f"{digest}.speech_token.npy"
                np.save(aligned_motion_token, token, allow_pickle=False)
                np.save(aligned_speech_token, speech, allow_pickle=False)
                record["motion_token"] = str(aligned_motion_token)
                record["speech_token"] = str(aligned_speech_token)
                frames = common
            np.save(hubert_path, hubert_value.numpy().astype(np.float16), allow_pickle=False)
            np.save(prosody_path, prosody_value[:frames], allow_pickle=False)
            np.save(motion_path, raw_motion[:frames, :52].astype(np.float32), allow_pickle=False)
            record["hubert_feature"] = str(hubert_path)
            record["prosody"] = str(prosody_path)
            record["motion_52"] = str(motion_path)
            record["hubert_model"] = hubert_name
            completed.append(record)
            report.append({"id": record_id, "frames": frames, "hubert_dim": int(hubert_value.size(1))})

    with output.open("w", encoding="utf-8") as stream:
        for record in completed:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (output.parent / f"{output.stem}.feature_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
