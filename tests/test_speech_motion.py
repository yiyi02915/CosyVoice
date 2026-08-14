import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cosyvoice.multimodal.lora import LoRALinear
from cosyvoice.multimodal.motion_tokenizer import (
    CausalFSQMotionTokenizerAdapter,
    MotionTokenizerContract,
)
from cosyvoice.multimodal.speech_motion_lm import SpeechTextToMotionLM
from cosyvoice.multimodal.motion_refiner import CausalMotionRefiner
from cosyvoice.multimodal.speech_motion_processor import (
    speech_motion_jsonl_opener,
)
from cosyvoice.multimodal.speech_motion_runtime import SpeechTextToMotionRuntime
from cosyvoice.multimodal.speech_motion_sequence import (
    SpeechMotionControl,
    SpeechMotionModality,
    pack_speech_motion_examples,
)
from cosyvoice.utils.common import IGNORE_ID


class TextLayer(nn.Module):
    def __init__(self, vocab, size):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, size)


class Middle(nn.Module):
    def __init__(self, vocab, size):
        super().__init__()
        self.model = TextLayer(vocab, size)


class DummyBackbone(nn.Module):
    def __init__(self, size=16, vocab=128):
        super().__init__()
        self.model = Middle(vocab, size)
        self.projection = nn.Linear(size, size)

    def forward(self, inputs, lengths):
        return self.projection(inputs), None

    def forward_one_step(self, inputs, masks, cache=None):
        return self.projection(inputs), cache


class DummyLoRABackbone(DummyBackbone):
    def __init__(self, size=16, vocab=128):
        super().__init__(size, vocab)
        self.q_proj = nn.Linear(size, size)

    def forward(self, inputs, lengths):
        return self.q_proj(inputs), None

    def forward_one_step(self, inputs, masks, cache=None):
        return self.q_proj(inputs), cache


class FakeCausalFSQ(nn.Module):
    motion_dim = 61
    codebook_size = 32

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def get_codes(self, motion):
        return (motion[..., 0] * 31).round().long().clamp(0, 31)

    def decode_from_indices(self, token):
        if token.ndim == 3:
            token = token.squeeze(-1)
        return token.float().unsqueeze(-1).expand(-1, -1, 61) / 31.0


def example(offset=0):
    return {
        "utt": f"utt-{offset}",
        "task": "speech_text_to_motion",
        "text_token": [1, 2, 3],
        "speech_token": [4, 5, 6, 7],
        "motion_token": [8, 9, 10, 11],
        "motion_52": torch.linspace(0, 1, 4).view(4, 1).expand(4, 52).clone(),
        "hubert_feature": torch.randn(4, 768),
        "prosody": torch.randn(4, 4),
        "loss_scale": 1.0,
    }


class SequenceTest(unittest.TestCase):
    def test_three_frame_queries_are_supervised_and_history_is_causal(self):
        packed = pack_speech_motion_examples([example()], motion_vocab_size=32)
        targets = packed.motion_targets[0]
        self.assertEqual(
            targets[targets != IGNORE_ID].tolist(), [8, 9, 10, 11]
        )
        task = torch.nonzero(
            (packed.modalities[0] == int(SpeechMotionModality.CONTROL))
            & (packed.token_ids[0] == int(SpeechMotionControl.TASK))
        ).item()
        self.assertEqual(
            packed.modalities[0, task + 1 :].tolist(),
            [int(SpeechMotionModality.SPEECH)] * 3
            + [int(SpeechMotionModality.QUERY)] * 3
            + [int(SpeechMotionModality.MOTION)] * 3
            + [int(SpeechMotionModality.SPEECH)]
            + [int(SpeechMotionModality.QUERY)]
            + [int(SpeechMotionModality.MOTION)],
        )
        query_positions = packed.modalities == int(SpeechMotionModality.QUERY)
        self.assertTrue(torch.all(packed.motion_targets[query_positions] >= 0))
        self.assertTrue(torch.all(packed.motion_targets[~query_positions] == IGNORE_ID))

    def test_rejects_future_padding(self):
        value = example()
        value["motion_token"] = [1]
        with self.assertRaises(ValueError):
            pack_speech_motion_examples([value], 32)


class ModelTest(unittest.TestCase):
    def make_model(self, backbone=None, lora=False):
        return SpeechTextToMotionLM(
            llm_input_size=16,
            llm_output_size=16,
            speech_token_size=32,
            motion_vocab_size=32,
            llm=backbone or DummyBackbone(),
            enable_lora=lora,
            stage1_warmup_epochs=2,
        )

    def test_forward_backward_only_trains_motion_path_in_warmup(self):
        model = self.make_model().train()
        model.set_epoch(0)
        output = model({"examples": [example(0), example(1)]}, "cpu")
        output["loss"].backward()
        self.assertTrue(output["motion_tokens"].is_floating_point())
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertIsNotNone(model.motion_decoder.weight.grad)
        self.assertIsNotNone(model.motion_embedding.weight.grad)
        self.assertIsNone(model.speech_embedding.weight.grad)
        self.assertIsNone(model.llm_decoder.weight.grad)

    def test_sync_loss_uses_time_shifted_negatives(self):
        model = self.make_model().train()
        value = example()
        value["speech_token"] = list(range(4, 34))
        value["motion_token"] = [index % 32 for index in range(30)]
        value["motion_52"] = torch.rand(30, 52)
        value["hubert_feature"] = torch.rand(30, 768)
        value["prosody"] = torch.rand(30, 4)
        output = model({"examples": [value]}, "cpu")
        self.assertTrue(torch.isfinite(output["sync_loss"]))
        self.assertGreaterEqual(float(output["sync_loss"]), 0.0)

    def test_motion_history_dropout_uses_reserved_mask_embedding(self):
        model = self.make_model().train()
        model.history_motion_dropout = 1.0
        packed = pack_speech_motion_examples([example()], 32).to("cpu")
        embedded = model._embed_packed(packed)
        motion_positions = packed.modalities == int(SpeechMotionModality.MOTION)
        # modality embedding starts at zero, so every masked motion position
        # must equal the reserved mask embedding exactly.
        expected = model.motion_embedding.weight[model.motion_mask_token]
        self.assertTrue(torch.allclose(embedded[motion_positions], expected))

    def test_lora_is_gated_for_first_two_epochs(self):
        model = self.make_model(DummyLoRABackbone(), lora=True).train()
        self.assertIsInstance(model.llm.q_proj, LoRALinear)
        model.set_epoch(0)
        model({"examples": [example()]}, "cpu")["loss"].backward()
        self.assertIsNone(model.llm.q_proj.lora_a.weight.grad)
        model.zero_grad(set_to_none=True)
        model.set_epoch(2)
        model({"examples": [example()]}, "cpu")["loss"].backward()
        self.assertIsNotNone(model.llm.q_proj.lora_a.weight.grad)

    def test_lora_can_be_enabled_for_inference(self):
        model = self.make_model(DummyLoRABackbone(), lora=True)
        self.assertFalse(model.llm.q_proj.active)
        model.enable_lora_for_inference()
        self.assertTrue(model.llm.q_proj.active)

    def test_autoregressive_generation_is_one_motion_per_speech(self):
        model = self.make_model().eval()
        token = model.generate_motion_tokens(
            text_token=[1, 2], speech_token=[3, 4, 5, 6]
        )
        self.assertEqual(token.shape, (4,))
        self.assertTrue(torch.all((token >= 0) & (token < 32)))

    def test_official_checkpoint_shape_guard(self):
        model = self.make_model()
        state = {
            key: value
            for key, value in model.state_dict().items()
            if key in {
                "llm_embedding.weight",
                "speech_embedding.weight",
                "llm_decoder.weight",
                "llm_decoder.bias",
            }
        }
        model.load_state_dict(state, strict=False)
        state["speech_embedding.weight"] = torch.zeros(99, 16)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(state, strict=False)


class TokenizerAndRuntimeTest(unittest.TestCase):
    def contract(self):
        return MotionTokenizerContract(
            backend="fake-causal-fsq",
            version="1",
            input_dim=61,
            frame_rate=25,
            vocab_size=32,
            tokens_per_frame=1,
            config_sha256="a" * 64,
            checkpoint_sha256="b" * 64,
        )

    def test_61d_causal_fsq_adapter_encodes_and_decodes(self):
        adapter = CausalFSQMotionTokenizerAdapter(
            FakeCausalFSQ(), 32, 61, contract=self.contract()
        )
        motion = torch.rand(2, 5, 61)
        token = adapter.encode_coarse(motion)
        decoded = adapter.decode_tokens(token)
        self.assertEqual(token.shape, (2, 5))
        self.assertEqual(decoded.shape, (2, 5, 61))
        self.assertTrue(all(not parameter.requires_grad for parameter in adapter.model.parameters()))

    def test_runtime_returns_25_fps_motion(self):
        model = SpeechTextToMotionLM(
            16, 16, 32, DummyBackbone(), motion_vocab_size=32, enable_lora=False
        ).eval()
        adapter = CausalFSQMotionTokenizerAdapter(
            FakeCausalFSQ(), 32, 61, contract=self.contract()
        )
        runtime = SpeechTextToMotionRuntime(
            model,
            text_tokenizer=lambda text: [1, 2],
            speech_tokenizer=lambda speech: [3, 4, 5],
            motion_tokenizer=adapter,
            audio_feature_extractor=lambda speech, frames: {
                "hubert_feature": torch.zeros(frames, 768),
                "prosody": torch.zeros(frames, 4),
            },
        )
        chunks = list(runtime.generate_motion(torch.zeros(16000), "hello"))
        self.assertEqual(chunks[0]["motion_chunk"].shape, (3, 52))
        self.assertTrue(
            torch.allclose(
                chunks[0]["timestamps"], torch.tensor([0.0, 0.04, 0.08])
            )
        )

    def test_manifest_contract_is_mandatory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract_path = root / "contract.json"
            contract_path.write_text(
                json.dumps(self.contract().to_dict()), encoding="utf-8"
            )
            token_path = root / "motion.npy"
            np.save(token_path, np.array([1, 2, 3], dtype=np.int64))
            record = {
                "id": "item",
                "text": "hello",
                "text_token": [1],
                "speech_token": [2, 3, 4],
                "motion_token": str(token_path),
                "motion_52": np.zeros((3, 52), dtype=np.float32).tolist(),
                "hubert_feature": np.zeros((3, 768), dtype=np.float32).tolist(),
                "prosody": np.zeros((3, 4), dtype=np.float32).tolist(),
                "motion_tokenizer_contract_sha256": self.contract().sha256,
            }
            manifest = root / "data.jsonl"
            manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
            output = list(
                speech_motion_jsonl_opener(
                    [{"src": str(manifest)}],
                    motion_tokenizer_contract=str(contract_path),
                )
            )
            self.assertEqual(len(output), 1)
            record["motion_tokenizer_contract_sha256"] = "0" * 64
            manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertFalse(
                list(
                    speech_motion_jsonl_opener(
                        [{"src": str(manifest)}],
                        motion_tokenizer_contract=str(contract_path),
                    )
                )
            )


class RefinerTest(unittest.TestCase):
    def test_refiner_is_causal_and_backward_is_finite(self):
        model = CausalMotionRefiner(hubert_dim=8, qwen_dim=16, hidden_size=32)
        decoded = torch.rand(2, 12, 52)
        hubert = torch.rand(2, 12, 8)
        prosody = torch.rand(2, 12, 4)
        hidden = torch.rand(2, 12, 16)
        first = model(decoded, hubert, prosody, hidden)
        changed = decoded.clone()
        changed[:, 8:] = torch.rand_like(changed[:, 8:])
        second = model(changed, hubert, prosody, hidden)
        self.assertTrue(torch.allclose(first[:, :8], second[:, :8]))
        losses = model.losses(first, torch.rand_like(first))
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))


if __name__ == "__main__":
    unittest.main()
