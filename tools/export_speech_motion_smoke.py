"""Export epoch-19 speech-token and strict-AR motion diagnostics.

This tool deliberately targets the original one-speech-token/one-motion-token
Stage-1 model.  It does not train or instantiate the later blockwise model.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch


META_COLUMNS = {
    "timecode", "timestamp", "timestamp_25hz", "frame",
    "blendshapecount", "blendshape_count",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def token_array(value: Any, root: Path, name: str) -> np.ndarray:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        if path.suffix == ".npy":
            value = np.load(path, allow_pickle=False)
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
    result = np.asarray(value, dtype=np.int64).reshape(-1)
    if result.size == 0:
        raise ValueError(f"{name} is empty")
    return result


def resolve_record_path(record: Mapping[str, Any], root: Path, *names: str) -> Path:
    for name in names:
        if record.get(name):
            path = Path(str(record[name]))
            return path if path.is_absolute() else (root / path).resolve()
    raise KeyError(f"record has none of {names}")


def read_motion52(path: Path) -> tuple[np.ndarray, List[str]]:
    import pandas as pd

    frame = pd.read_csv(path)
    columns = [column for column in frame.columns if column.lower() not in META_COLUMNS]
    if len(columns) < 52:
        raise ValueError(f"{path} has only {len(columns)} motion columns")
    columns = columns[:52]
    value = frame[columns].to_numpy(dtype=np.float32)
    if value.ndim != 2 or value.shape[0] == 0 or not np.isfinite(value).all():
        raise ValueError(f"{path} contains invalid motion")
    return value, columns


def motion_energy(path: Path) -> float:
    value, _ = read_motion52(path)
    return float(np.abs(np.diff(value, axis=0)).mean()) if len(value) > 1 else 0.0


def stratified_records(
    prepared: Sequence[Mapping[str, Any]],
    source_by_id: Mapping[str, Mapping[str, Any]],
    source_root: Path,
    limit: int,
) -> List[Dict[str, Any]]:
    """Select equal emotion quotas and round-robin motion-energy quartiles."""
    candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in prepared:
        record_id = str(item.get("id", item.get("key", "")))
        if not record_id or record_id not in source_by_id:
            continue
        source = dict(source_by_id[record_id])
        path = resolve_record_path(source, source_root, "motion", "motion_path")
        candidates[str(source.get("emotion", "unknown"))].append(
            {"prepared": dict(item), "source": source, "energy": motion_energy(path)}
        )
    if not candidates:
        raise ValueError("no prepared records could be joined to the source manifest")

    emotions = sorted(candidates)
    quotas = {name: limit // len(emotions) for name in emotions}
    for name in emotions[: limit % len(emotions)]:
        quotas[name] += 1
    selected: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    for emotion in emotions:
        ordered = sorted(candidates[emotion], key=lambda value: (value["energy"], value["prepared"]["id"]))
        quartiles = [list(bucket) for bucket in np.array_split(ordered, 4) if len(bucket)]
        current: List[Dict[str, Any]] = []
        while quartiles and len(current) < quotas[emotion]:
            active = []
            for bucket in quartiles:
                if bucket:
                    index = (len(bucket) - 1) // 2
                    current.append(bucket.pop(index))
                    if len(current) >= quotas[emotion]:
                        break
                if bucket:
                    active.append(bucket)
            quartiles = active
        selected.extend(current)
        leftovers.extend(item for bucket in quartiles for item in bucket)
    if len(selected) < limit:
        leftovers.sort(key=lambda value: (value["prepared"]["id"], value["energy"]))
        selected.extend(leftovers[: limit - len(selected)])
    if len(selected) < limit:
        raise ValueError(f"requested {limit} smoke records but only found {len(selected)}")
    return sorted(selected[:limit], key=lambda value: value["prepared"]["id"])


def edit_distance(first: Sequence[int], second: Sequence[int]) -> int:
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, 1):
        current = [row]
        for column, right in enumerate(second, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (int(left) != int(right)),
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_rate(first: Sequence[int], second: Sequence[int]) -> float:
    return edit_distance(first, second) / max(len(first), 1)


def sequence_similarity(first: Sequence[int], second: Sequence[int]) -> float:
    return 1.0 - min(1.0, normalized_edit_rate(first, second))


def rank_values(values: Sequence[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(len(order), dtype=np.float64)
    return ranks


def spearman(first: Sequence[float], second: Sequence[float]) -> float | None:
    if len(first) < 2 or len(first) != len(second):
        return None
    left, right = rank_values(first), rank_values(second)
    if left.std() < 1e-12 or right.std() < 1e-12:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", value).strip("._") or "sample"


def write_tokens(path: Path, value: Sequence[int]) -> None:
    path.write_text(json.dumps([int(token) for token in value]), encoding="utf-8")


def log_mel(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    import torchaudio

    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=1024, hop_length=240,
        win_length=960, n_mels=80, power=2.0,
    ).to(waveform.device)
    return torch.log1p(transform(waveform).clamp_min(0.0)).squeeze(0)


def align_feature(value: torch.Tensor, frames: int) -> torch.Tensor:
    import torch.nn.functional as functional

    if value.size(-1) == frames:
        return value
    return functional.interpolate(
        value.unsqueeze(0), size=frames, mode="linear", align_corners=False
    ).squeeze(0)


def energy_curve(waveform: torch.Tensor, frames: int) -> np.ndarray:
    import torch.nn.functional as functional

    value = waveform.flatten().float()
    size = max(1, math.ceil(value.numel() / max(frames, 1)))
    padded = functional.pad(value, (0, frames * size - value.numel()))
    return padded.reshape(frames, size).square().mean(-1).sqrt().cpu().numpy()


def save_audio_plot(
    source: torch.Tensor,
    reconstruction: torch.Tensor,
    sample_rate: int,
    output: Path,
) -> tuple[float, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source_mel = log_mel(source, sample_rate).cpu()
    reconstructed_mel = log_mel(reconstruction, sample_rate).cpu()
    aligned_reconstruction = align_feature(reconstructed_mel, source_mel.size(1))
    mel_l1 = float((source_mel - aligned_reconstruction).abs().mean())
    frames = max(1, round(source.numel() / sample_rate * 25))
    source_energy = energy_curve(source, frames)
    reconstruction_energy = energy_curve(reconstruction, frames)
    energy_corr = (
        float(np.corrcoef(source_energy, reconstruction_energy)[0, 1])
        if source_energy.std() > 1e-12 and reconstruction_energy.std() > 1e-12
        else 0.0
    )

    figure, axes = plt.subplots(3, 2, figsize=(15, 9))
    for column, (name, waveform, mel) in enumerate(
        (("source", source, source_mel), ("speech-token reconstruction", reconstruction, reconstructed_mel))
    ):
        time = np.arange(waveform.numel()) / sample_rate
        axes[0, column].plot(time, waveform.flatten().cpu().numpy(), linewidth=0.5)
        axes[0, column].set_title(f"{name} waveform")
        axes[1, column].imshow(mel.numpy(), origin="lower", aspect="auto")
        axes[1, column].set_title(f"{name} log-mel")
        curve = source_energy if column == 0 else reconstruction_energy
        axes[2, column].plot(np.arange(len(curve)) / 25.0, curve, linewidth=0.8)
        axes[2, column].set_title(f"{name} RMS energy (25 Hz)")
        axes[2, column].set_xlabel("seconds")
    figure.suptitle(f"mel L1={mel_l1:.4f}; energy correlation={energy_corr:.4f}")
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return mel_l1, energy_corr


def load_csv_visualizer(path: Path):
    spec = importlib.util.spec_from_file_location("csv_diff_viz", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "compare_csv_files"):
        raise AttributeError(f"{path} has no compare_csv_files")
    return module.compare_csv_files


def write_trace(
    path: Path,
    speech: Sequence[int],
    retokenized: Sequence[int],
    predicted: Sequence[int],
    reference: Sequence[int],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "frame", "time_seconds", "speech_token", "retokenized_speech_token",
                "predicted_motion_token", "reference_motion_token", "motion_token_correct",
            ],
        )
        writer.writeheader()
        for index in range(len(speech)):
            writer.writerow(
                {
                    "frame": index,
                    "time_seconds": f"{index / 25.0:.2f}",
                    "speech_token": int(speech[index]),
                    "retokenized_speech_token": int(retokenized[index]) if index < len(retokenized) else "",
                    "predicted_motion_token": int(predicted[index]),
                    "reference_motion_token": int(reference[index]),
                    "motion_token_correct": int(predicted[index]) == int(reference[index]),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qwen-pretrain-path", required=True)
    parser.add_argument("--prepared-manifest", required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--cosyvoice2-model-dir", required=True)
    parser.add_argument("--decoder-flow-checkpoint", default="")
    parser.add_argument("--decoder-hift-checkpoint", default="")
    parser.add_argument("--matcha-root", default="")
    parser.add_argument("--tokenizer-source", required=True)
    parser.add_argument("--tokenizer-config", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--csv-viz-script", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--motion-vocab-size", type=int, default=1000)
    parser.add_argument("--motion-input-dim", type=int, default=61)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    preliminary = parse_args()
    matcha_root = (
        Path(preliminary.matcha_root).resolve()
        if preliminary.matcha_root
        else Path(__file__).resolve().parents[1] / "third_party" / "Matcha-TTS"
    )
    if matcha_root.is_dir() and str(matcha_root) not in sys.path:
        sys.path.insert(0, str(matcha_root))
    import pandas as pd
    import torchaudio
    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.cli.model import CosyVoice2Model
    from cosyvoice.multimodal.motion_tokenizer import CausalFSQMotionTokenizerAdapter
    from cosyvoice.utils.file_utils import load_wav
    from tools.tokenize_emovoice_causal_fsq import build_model_factory

    args = preliminary
    if args.limit < 1:
        raise ValueError("--limit must be positive")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    prepared_path = Path(args.prepared_manifest).resolve()
    source_path = Path(args.source_manifest).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    prepared = read_jsonl(prepared_path)
    source_records = read_jsonl(source_path)
    source_by_id = {
        str(record.get("id", record.get("key"))): record for record in source_records
    }
    selected = stratified_records(prepared, source_by_id, source_path.parent, args.limit)

    with Path(args.config).open("r", encoding="utf-8") as stream:
        config = load_hyperpyyaml(
            stream,
            overrides={
                "qwen_pretrain_path": args.qwen_pretrain_path,
                "motion_vocab_size": args.motion_vocab_size,
            },
        )
    motion_model = config["llm"]
    motion_model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=False)
    motion_model.enable_lora_for_inference()
    motion_model.to(device).eval()
    motion_tokenizer = CausalFSQMotionTokenizerAdapter.from_paths(
        args.tokenizer_config,
        args.tokenizer_checkpoint,
        build_model_factory(Path(args.tokenizer_source).resolve()),
        input_dim=args.motion_input_dim,
        device=device,
        version="epoch19-smoke",
    )
    if motion_tokenizer.vocab_size != args.motion_vocab_size:
        raise ValueError("motion tokenizer/model vocabulary mismatch")

    decoder_dir = Path(args.cosyvoice2_model_dir).resolve()
    with (decoder_dir / "cosyvoice2.yaml").open("r", encoding="utf-8") as stream:
        decoder_config = load_hyperpyyaml(
            stream,
            overrides={"qwen_pretrain_path": str(decoder_dir / "CosyVoice-BlankEN")},
        )
    decoder_frontend = CosyVoiceFrontEnd(
        decoder_config["get_tokenizer"],
        decoder_config["feat_extractor"],
        str(decoder_dir / "campplus.onnx"),
        str(decoder_dir / "speech_tokenizer_v2.onnx"),
        str(decoder_dir / "spk2info.pt"),
        decoder_config["allowed_special"],
    )
    decoder_model = CosyVoice2Model(
        decoder_config["llm"], decoder_config["flow"], decoder_config["hift"], False
    )
    flow_checkpoint = Path(args.decoder_flow_checkpoint).resolve() if args.decoder_flow_checkpoint else decoder_dir / "flow.pt"
    hift_checkpoint = Path(args.decoder_hift_checkpoint).resolve() if args.decoder_hift_checkpoint else decoder_dir / "hift.pt"
    decoder_model.load(
        str(decoder_dir / "llm.pt"), str(flow_checkpoint), str(hift_checkpoint)
    )
    if hasattr(decoder_model, "llm"):
        del decoder_model.llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cosyvoice = SimpleNamespace(
        model=decoder_model,
        frontend=decoder_frontend,
        sample_rate=int(decoder_config["sample_rate"]),
    )
    compare_csv = load_csv_visualizer(Path(args.csv_viz_script).resolve())

    summaries: List[Dict[str, Any]] = []
    prepared_root, source_root = prepared_path.parent, source_path.parent
    with torch.inference_mode():
        for item in selected:
            record, source_record = item["prepared"], item["source"]
            record_id = str(record["id"])
            sample_dir = output_root / safe_name(record_id)
            sample_dir.mkdir(parents=True, exist_ok=True)
            speech = token_array(record["speech_token"], prepared_root, "speech_token")
            reference = token_array(record["motion_token"], prepared_root, "motion_token")
            if len(speech) != len(reference):
                raise ValueError(f"{record_id}: speech/motion token length mismatch")
            if speech.min() < 0 or speech.max() >= 6561:
                raise ValueError(f"{record_id}: speech token outside [0,6560]")
            if reference.min() < 0 or reference.max() >= args.motion_vocab_size:
                raise ValueError(f"{record_id}: motion token outside vocabulary")

            predicted_tensor = motion_model.generate_motion_tokens(
                text_token=record["text_token"], speech_token=speech,
                temperature=0.0, top_k=1,
            )
            predicted = predicted_tensor.detach().cpu().numpy().astype(np.int64)
            if predicted.shape != reference.shape:
                raise ValueError(f"{record_id}: strict AR generated wrong token count")

            audio_path = resolve_record_path(source_record, source_root, "audio", "wav_path")
            source_16k = load_wav(str(audio_path), 16000)
            source_24k = torchaudio.functional.resample(source_16k, 16000, cosyvoice.sample_rate)
            embedding = cosyvoice.frontend._extract_spk_embedding(str(audio_path))
            decoder_input = {
                "source_speech_token": torch.from_numpy(speech).unsqueeze(0).to(torch.int32),
                "flow_prompt_speech_token": torch.zeros(1, 0, dtype=torch.int32),
                "prompt_speech_feat": torch.zeros(1, 0, 80),
                "flow_embedding": embedding,
            }
            chunks = [value["tts_speech"] for value in cosyvoice.model.tts(**decoder_input, stream=False)]
            reconstruction = torch.cat(chunks, dim=1).cpu()
            if reconstruction.numel() == 0 or not torch.isfinite(reconstruction).all():
                raise ValueError(f"{record_id}: token2wav returned invalid audio")
            torchaudio.save(str(sample_dir / "source.wav"), source_24k, cosyvoice.sample_rate)
            torchaudio.save(
                str(sample_dir / "speech_token_reconstruction.wav"), reconstruction,
                cosyvoice.sample_rate,
            )
            retokenized, _ = cosyvoice.frontend._extract_speech_token(
                str(sample_dir / "speech_token_reconstruction.wav")
            )
            retokenized_value = retokenized.detach().cpu().reshape(-1).numpy().astype(np.int64)
            roundtrip_prediction = motion_model.generate_motion_tokens(
                text_token=record["text_token"], speech_token=retokenized_value,
                temperature=0.0, top_k=1,
            ).detach().cpu().numpy().astype(np.int64)

            write_tokens(sample_dir / "speech_token.json", speech)
            write_tokens(sample_dir / "retokenized_speech_token.json", retokenized_value)
            write_tokens(sample_dir / "predicted_motion_token.json", predicted)
            write_tokens(sample_dir / "reference_motion_token.json", reference)
            write_tokens(sample_dir / "roundtrip_predicted_motion_token.json", roundtrip_prediction)
            np.save(sample_dir / "speech_token.npy", speech, allow_pickle=False)
            np.save(sample_dir / "predicted_motion_token.npy", predicted, allow_pickle=False)
            write_trace(sample_dir / "token_trace.csv", speech, retokenized_value, predicted, reference)

            decoded = motion_tokenizer.decode_tokens(
                torch.from_numpy(predicted).to(device).unsqueeze(0)
            )[0, :, :52].detach().cpu().numpy()
            motion_path = resolve_record_path(source_record, source_root, "motion", "motion_path")
            target, columns = read_motion52(motion_path)
            common = min(len(decoded), len(target))
            if abs(len(decoded) - len(target)) > 1:
                raise ValueError(f"{record_id}: decoded/source motion differ by more than one frame")
            decoded, target = decoded[:common], target[:common]
            if common > 1:
                velocity_mae = float(
                    np.mean(np.abs(np.diff(decoded, axis=0) - np.diff(target, axis=0)))
                )
            else:
                velocity_mae = 0.0
            predicted_csv = sample_dir / "predicted_motion_52d.csv"
            target_csv = sample_dir / "target_motion_52d.csv"
            pd.DataFrame(decoded, columns=columns).to_csv(predicted_csv, index=False)
            pd.DataFrame(target, columns=columns).to_csv(target_csv, index=False)
            motion_report = compare_csv(
                target_csv, predicted_csv, sample_dir / "motion_52d.png",
                stats_output=sample_dir / "motion_52d_stats.csv",
                summary_output=sample_dir / "motion_52d_summary.json",
            )
            mel_l1, energy_corr = save_audio_plot(
                source_24k, reconstruction, cosyvoice.sample_rate,
                sample_dir / "audio_compare.png",
            )
            token_accuracy = float(np.mean(predicted == reference))
            roundtrip_error = normalized_edit_rate(speech, retokenized_value)
            roundtrip_motion_error = normalized_edit_rate(predicted, roundtrip_prediction)
            duration_expected = len(speech) / 25.0
            duration_reconstructed = reconstruction.numel() / cosyvoice.sample_rate
            metrics = {
                "id": record_id,
                "emotion": str(source_record.get("emotion", "unknown")),
                "motion_energy": float(item["energy"]),
                "frames": len(speech),
                "speech_token_roundtrip_error_rate": roundtrip_error,
                "speech_token_roundtrip_similarity": sequence_similarity(speech, retokenized_value),
                "roundtrip_motion_token_error_rate": roundtrip_motion_error,
                "motion_token_accuracy": token_accuracy,
                "motion_52d_mae": float(motion_report["overall"]["mae"]),
                "motion_52d_rmse": float(motion_report["overall"]["rmse"]),
                "motion_52d_velocity_mae": velocity_mae,
                "source_duration_seconds": source_24k.numel() / cosyvoice.sample_rate,
                "expected_token_duration_seconds": duration_expected,
                "reconstructed_duration_seconds": duration_reconstructed,
                "reconstructed_to_expected_duration_ratio": duration_reconstructed / max(duration_expected, 1e-8),
                "audio_log_mel_l1": mel_l1,
                "audio_energy_correlation": energy_corr,
            }
            (sample_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summaries.append(metrics)
            print(json.dumps({"completed": len(summaries), **metrics}, ensure_ascii=False))

    pd.DataFrame(summaries).to_csv(output_root / "summary.csv", index=False)
    audio_error = [item["speech_token_roundtrip_error_rate"] for item in summaries]
    motion_error = [1.0 - item["motion_token_accuracy"] for item in summaries]
    motion_mae = [item["motion_52d_mae"] for item in summaries]
    motion_velocity_mae = [item["motion_52d_velocity_mae"] for item in summaries]
    aggregate = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "records": len(summaries),
        "frame_rate": 25,
        "motion_dimension": 52,
        "mean_speech_token_roundtrip_error_rate": float(np.mean(audio_error)),
        "mean_motion_token_accuracy": float(np.mean([item["motion_token_accuracy"] for item in summaries])),
        "mean_motion_52d_mae": float(np.mean(motion_mae)),
        "mean_motion_52d_velocity_mae": float(np.mean(motion_velocity_mae)),
        "spearman_audio_error_vs_motion_token_error": spearman(audio_error, motion_error),
        "spearman_audio_error_vs_motion_52d_mae": spearman(audio_error, motion_mae),
        "samples": summaries,
    }
    (output_root / "summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(audio_error, motion_error, s=18, alpha=0.75)
    axes[0].set_xlabel("speech-token round-trip error")
    axes[0].set_ylabel("motion-token error")
    axes[1].scatter(audio_error, motion_mae, s=18, alpha=0.75)
    axes[1].set_xlabel("speech-token round-trip error")
    axes[1].set_ylabel("52D motion MAE")
    figure.tight_layout()
    figure.savefig(output_root / "audio_vs_motion_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
