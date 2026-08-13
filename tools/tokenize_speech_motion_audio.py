"""Generate CosyVoice2 text and 25 Hz speech tokens for JSONL records."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def load_records(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--qwen-token-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--token-dir", required=True)
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--maximum-seconds", type=float, default=30.0)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=8,
        help="Concurrent audio/tokenizer jobs; the official extractor uses 8.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N records; zero processes the full manifest.",
    )
    args = parser.parse_args()

    import onnxruntime
    import torch
    import torchaudio
    import whisper
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    token_dir = Path(args.token_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    token_dir.mkdir(parents=True, exist_ok=True)
    text_tokenizer = get_qwen_tokenizer(
        token_path=args.qwen_token_path,
        skip_special_tokens=True,
        version="cosyvoice2",
    )
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.intra_op_num_threads = 1
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if args.provider == "cuda"
        else ["CPUExecutionProvider"]
    )
    session = onnxruntime.InferenceSession(
        args.onnx_path, sess_options=options, providers=providers
    )
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")

    def process(item: tuple[int, Dict[str, Any]]):
        index, source_record = item
        record = dict(source_record)
        record_id = str(record.get("id", f"row-{index}"))
        if "audio" not in record or "text" not in record:
            raise ValueError(f"{record_id} requires audio and text")
        audio_path = Path(str(record["audio"]))
        if not audio_path.is_absolute():
            audio_path = source.parent / audio_path
        audio, sample_rate = torchaudio.load(audio_path, backend="soundfile")
        if audio.size(0) > 1:
            audio = audio.mean(0, keepdim=True)
        if sample_rate != 16000:
            audio = torchaudio.functional.resample(audio, sample_rate, 16000)
        duration = audio.size(1) / 16000.0
        if not 0 < duration <= args.maximum_seconds:
            raise ValueError(
                f"{audio_path} duration {duration:.2f}s is outside "
                f"(0,{args.maximum_seconds}]"
            )
        digest = hashlib.sha1(f"{index}:{record_id}".encode("utf-8")).hexdigest()[:12]
        destination = token_dir / f"{digest}.speech_token.npy"
        if destination.is_file():
            speech_token = np.load(destination, allow_pickle=False)
            speech_token = np.asarray(speech_token, dtype=np.int64).reshape(-1)
        else:
            feature = whisper.log_mel_spectrogram(audio, n_mels=128)
            speech_token = session.run(
                None,
                {
                    session.get_inputs()[0].name: feature.cpu().numpy(),
                    session.get_inputs()[1].name: np.array(
                        [feature.shape[2]], dtype=np.int32
                    ),
                },
            )[0].reshape(-1).astype(np.int64)
        if (
            speech_token.size == 0
            or speech_token.min() < 0
            or speech_token.max() >= 6561
        ):
            raise ValueError(f"{audio_path} produced invalid CosyVoice2 speech tokens")
        text_token = text_tokenizer.encode(
            str(record["text"]), allowed_special="all"
        )
        if not text_token:
            raise ValueError(f"{record_id} produced no text tokens")
        if not destination.is_file():
            np.save(destination, speech_token, allow_pickle=False)
        record["audio"] = str(audio_path.resolve())
        record["speech_token"] = str(destination)
        record["text_token"] = [int(token) for token in text_token]
        return record, {
            "id": record_id,
            "source_sample_rate": int(sample_rate),
            "duration": duration,
            "speech_frames": int(speech_token.size),
            "expected_25hz_frames": int(round(duration * 25)),
            "text_tokens": len(text_token),
            "output": str(destination),
        }

    records = load_records(source)
    if args.limit > 0:
        records = records[: args.limit]
    report = []
    with output.open("w", encoding="utf-8") as stream:
        with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
            for record, current_report in executor.map(process, enumerate(records)):
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                report.append(current_report)
    (output.parent / f"{output.stem}.speech_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
