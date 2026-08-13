import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


class ManifestToolTest(unittest.TestCase):
    def test_current_emovoice_layout_is_split_deterministically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            (root / "metadata").mkdir(parents=True)
            (root / "audio" / "angry").mkdir(parents=True)
            (root / "motion" / "angry").mkdir(parents=True)
            records = []
            for index in range(20):
                key = f"item-{index}"
                audio = root / "audio" / "angry" / f"{key}.wav"
                with wave.open(str(audio), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(24000)
                    stream.writeframes(b"\0\0" * 2400)
                motion = root / "motion" / "angry" / f"{key}_25HZ.csv"
                motion.write_text("header\n", encoding="utf-8")
                records.append(
                    {
                        "key": key,
                        "text": "hello",
                        "emotion": "angry",
                        "wav_path": f"angry/{key}.wav",
                        "motion_path": f"angry/{key}_25HZ.csv",
                    }
                )
            (root / "metadata" / "angry.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            command = [
                sys.executable,
                "-m",
                "tools.prepare_emovoice_speech_motion_manifest",
                "--dataset-root",
                str(root),
                "--cv-ratio",
                "0.2",
                "--seed",
                "7",
            ]
            subprocess.run(
                command + ["--output-dir", str(first)], check=True,
                capture_output=True, text=True,
            )
            subprocess.run(
                command + ["--output-dir", str(second)], check=True,
                capture_output=True, text=True,
            )
            self.assertEqual(
                (first / "train.jsonl").read_bytes(),
                (second / "train.jsonl").read_bytes(),
            )
            self.assertEqual(
                (first / "cv.jsonl").read_bytes(),
                (second / "cv.jsonl").read_bytes(),
            )
            train_ids = {
                json.loads(line)["id"]
                for line in (first / "train.jsonl").read_text().splitlines()
            }
            cv_ids = {
                json.loads(line)["id"]
                for line in (first / "cv.jsonl").read_text().splitlines()
            }
            self.assertFalse(train_ids & cv_ids)
            self.assertEqual(len(train_ids | cv_ids), 20)


if __name__ == "__main__":
    unittest.main()
