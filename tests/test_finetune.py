"""CPU-only LoRA smoke tests with synthetic data and a random miniature Llama."""

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from lvm_lite.finetune import _read_manifest, load_adapter, main, train_adapter, video_loss
from lvm_lite.model import OFFSET, LVMLite


class _ToyTokenizer(torch.nn.Linear):
    def get_code(self, x):
        return (x[:, 0, :16, :16] * 255).long().flatten(1)


def _tiny_model():
    config = LlamaConfig(
        vocab_size=40_192,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        pad_token_id=0,
    )
    model = LVMLite(LlamaForCausalLM(config), _ToyTokenizer(1, 1), "b" * 64)
    model.llm_sha256 = "a" * 64
    return model


class FinetuneTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(11)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = _tiny_model()
        self.output = self.root / "test.safetensors"
        self.codes = torch.randint(0, 8192, (1, 512))

    @torch.no_grad()
    def test_loss_masks_prompt_including_boundary(self):
        ids = self.codes + OFFSET
        labels = ids.clone()
        labels[:, :256] = -100
        expected = self.model.llm(input_ids=ids, labels=labels, use_cache=False).loss
        actual = video_loss(self.model, self.codes, prompt_frames=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "future"):
            video_loss(self.model, self.codes, prompt_frames=2)
        with self.assertRaisesRegex(ValueError, "Nonvisual"):
            video_loss(self.model, ids, prompt_frames=1)

    def test_training_and_merge(self):
        model = self.model
        before = {name: t.clone() for name, t in model.llm.state_dict().items()}
        # A repeated sequence makes a one-clip overfit easy to observe.
        codes = torch.zeros_like(self.codes)
        initial = video_loss(model, codes, 1).item()
        result = train_adapter(
            model,
            [codes] * 3,
            self.output,
            prompt_frames=1,
            rank=2,
            alpha=4.0,
            lr=0.01,
            gradient_checkpointing=True,
        )
        self.assertEqual(result["steps"], 3)
        self.assertLess(result["loss"], initial)
        self.assertFalse(model.llm.training or model.llm.is_gradient_checkpointing)
        self.assertFalse(any(p.requires_grad for p in model.llm.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.vq.parameters()))
        self.assertTrue(all(p.grad is None for p in model.llm.parameters()))
        for name, t in model.llm.state_dict().items():
            self.assertTrue(torch.equal(t, before[name]))
        adapter = load_file(self.output)
        self.assertEqual(len(adapter), 4)
        self.assertIs(load_adapter(model, self.output, result["sha256"]), model)
        self.assertLess(video_loss(model, codes, 1).item(), initial)
        for name, t in model.llm.state_dict().items():
            if name.endswith(("q_proj.weight", "v_proj.weight")):
                key = name.removeprefix("model.").removesuffix(".weight")
                expected = before[name] + 2 * adapter[key + ".b"] @ adapter[key + ".a"]
                torch.testing.assert_close(t, expected)
            else:
                self.assertTrue(torch.equal(t, before[name]))
        with self.assertRaisesRegex(ValueError, "already"):
            load_adapter(model, self.output)

    def test_rejected_adapter_never_changes_the_base(self):
        train_adapter(self.model, [self.codes], self.output, prompt_frames=1)
        with self.assertRaisesRegex(ValueError, "Adapter SHA-256"):
            load_adapter(self.model, self.output, "c" * 64)
        with safe_open(self.output, framework="pt", device="cpu") as file:
            metadata = file.metadata()
        original = load_file(self.output)
        key = "layers.0.self_attn.v_proj.b"
        damaged = self.root / "damaged.safetensors"
        weight = self.model.llm.model.layers[0].self_attn.q_proj.weight
        before = weight.clone()
        for changed, meta, message in [
            ({}, {"vq_sha256": "e" * 64}, "checkpoint"),
            ({}, {"llm_sha256": "d" * 64}, "checkpoint"),
            ({key: torch.zeros(1)}, {}, "shape"),
            ({key: torch.full_like(original[key], torch.inf)}, {}, "Nonfinite"),
            ({"unexpected": torch.zeros(1)}, {}, "Unexpected"),
        ]:
            with self.subTest(reason=message):
                save_file(original | changed, damaged, metadata=metadata | meta)
                with self.assertRaisesRegex(ValueError, message):
                    load_adapter(self.model, damaged)
                self.assertTrue(torch.equal(before, weight))

    def test_failure_restores_model_and_protects_output(self):
        layer = self.model.llm.model.layers[0].self_attn
        base = layer.v_proj
        with self.assertRaisesRegex(ValueError, "future"):
            train_adapter(self.model, [self.codes], self.output, prompt_frames=2)
        self.assertIs(layer.v_proj, base)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "new"):
            train_adapter(self.model, [self.codes], self.output, prompt_frames=1)
        self.assertEqual(self.output.read_bytes(), b"keep")

    def test_cli_on_local_synthetic_frames(self):
        manifest = self.root / "train.jsonl"
        folder = self.root / "clip"
        folder.mkdir()
        row = {"path": "clip", "indices": [0, 3]}
        manifest.write_text(json.dumps(row), encoding="utf-8")
        frames = np.zeros((2, 256, 256, 3), dtype=np.uint8)
        frames[1, :, :, 0] = 17

        def read_frames(path, indices):
            self.assertEqual((path, indices), (folder, [0, 3]))
            return frames

        output = io.StringIO()
        with (
            patch.dict(
                sys.modules, {"lvm_lite.video_io": SimpleNamespace(read_frames=read_frames)}
            ),
            patch("lvm_lite.finetune.load_model", return_value=self.model),
            redirect_stdout(output),
        ):
            main(
                [
                    "--model",
                    "1b",
                    "--manifest",
                    str(manifest),
                    "--prompt-frames",
                    "1",
                    "--device",
                    "cpu",
                    "--steps",
                    "1",
                    "--offline",
                    "--output",
                    str(self.output),
                ]
            )
        result = json.loads(output.getvalue().splitlines()[-1])
        self.assertTrue(np.isfinite(result["loss"]))
        load_adapter(self.model, self.output, result["sha256"])
        for indices in ([1], [1, 1], [2, 1], [0, 1.5], [0, 1, 2, 3, 4]):
            row["indices"] = indices
            manifest.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "indices"):
                _read_manifest(manifest, 1, 4)
