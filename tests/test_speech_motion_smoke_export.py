import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tools.export_speech_motion_smoke import (
    edit_distance,
    normalized_edit_rate,
    read_motion52,
    spearman,
    stratified_records,
)


class SpeechMotionSmokeExportTest(unittest.TestCase):
    def test_edit_distance_and_rate(self):
        self.assertEqual(edit_distance([1, 2, 3], [1, 4, 3]), 1)
        self.assertEqual(edit_distance([1, 2], [1, 2, 3]), 1)
        self.assertAlmostEqual(normalized_edit_rate([1, 2, 3], [1, 4, 3]), 1 / 3)

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(spearman([1], [1]))

    def test_read_motion_uses_only_first_52_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.csv"
            columns = ["frame", "timestamp"] + [f"c{i}" for i in range(61)]
            pd.DataFrame([[0, 0.0] + [i / 100 for i in range(61)]], columns=columns).to_csv(path, index=False)
            motion, names = read_motion52(path)
            self.assertEqual(motion.shape, (1, 52))
            self.assertEqual(names, [f"c{i}" for i in range(52)])

    def test_selection_balances_emotions_and_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, sources = [], {}
            for emotion in ("angry", "happy"):
                for index in range(8):
                    record_id = f"{emotion}-{index}"
                    motion = root / f"{record_id}.csv"
                    columns = ["frame", "timestamp"] + [f"c{i}" for i in range(52)]
                    rows = []
                    for frame in range(3):
                        rows.append([frame, frame / 25] + [frame * index / 100] * 52)
                    pd.DataFrame(rows, columns=columns).to_csv(motion, index=False)
                    prepared.append({"id": record_id})
                    sources[record_id] = {
                        "id": record_id, "emotion": emotion, "motion": str(motion)
                    }
            selected = stratified_records(prepared, sources, root, 8)
            counts = {}
            for item in selected:
                emotion = item["source"]["emotion"]
                counts[emotion] = counts.get(emotion, 0) + 1
            self.assertEqual(counts, {"angry": 4, "happy": 4})


if __name__ == "__main__":
    unittest.main()
