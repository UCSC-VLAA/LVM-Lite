"""Offline CPU tests using small random weights, no checkpoints or credentials."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from accelerate import init_empty_weights
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from lvm_lite.model import (
    OFFSET,
    LVMLite,
    _load_state,
    load_model,
    load_tokenizer,
    resolve_checkpoint,
)
from lvm_lite.vqgan import VQGANModel


def _write_snapshot(folder, config, weights, *, safe=False):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    path = folder / ("model.safetensors" if safe else "pytorch_model.bin")
    if safe:
        save_file(weights, str(path))
    else:
        torch.save(weights, path)
    return {
        "filename": path.name,
        "config": config,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.llm_config = dict(
            model_type="llama",
            vocab_size=40_192,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            max_position_embeddings=1024,
        )
        cls.vq_config = dict(
            hidden_channels=32,
            channel_mult=[1, 1, 1, 1, 1],
            num_res_blocks=1,
            num_embeddings=8192,
            z_channels=8,
            quantized_embed_dim=8,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cls.llm = LlamaForCausalLM(LlamaConfig(**cls.llm_config)).eval()
            cls.vq = VQGANModel.from_config(cls.vq_config).eval()
        state = cls.llm.state_dict()
        cls.legacy_key = "model.layers.0.self_attn.rotary_emb.inv_freq"
        state[cls.legacy_key] = cls.llm.model.rotary_emb.inv_freq.clone()
        cls.spec = {
            "llm": _write_snapshot(cls.root / "llm", cls.llm_config, state),
            "vq": _write_snapshot(cls.root / "vq", cls.vq_config, cls.vq.state_dict(), safe=True),
        }

    def test_reference_dimensions(self):
        # Check the two published sizes without allocating checkpoint storage.
        with init_empty_weights():
            for width, hidden, heads, layers, count in (
                (2048, 5504, 16, 22, 1_277_782_016),
                (3200, 8640, 32, 26, 3_478_902_400),
            ):
                config = LlamaConfig(
                    vocab_size=40_192,
                    hidden_size=width,
                    intermediate_size=hidden,
                    num_attention_heads=heads,
                    num_key_value_heads=heads,
                    num_hidden_layers=layers,
                    tie_word_embeddings=False,
                )
                llm = LlamaForCausalLM(config)
                self.assertEqual(sum(p.numel() for p in llm.parameters()), count)
            vq = VQGANModel()
            self.assertEqual(sum(p.numel() for p in vq.parameters()), 146_244_675)

    def test_local_load_and_logits(self):
        with patch("lvm_lite.model.hf_hub_download") as download:
            model = load_model(
                self.spec, llm_dir=self.root / "llm", vq_dir=self.root / "vq", offline=True
            )
            download.assert_not_called()
        self.assertEqual(model.vq_sha256, self.spec["vq"]["sha256"])
        self.assertFalse(model.llm.training or model.vq.training)
        self.assertFalse(any(p.is_meta or p.requires_grad for p in model.llm.parameters()))
        ids = torch.tensor([[32_000, 32_001, 40_191]])
        with torch.inference_mode():
            torch.testing.assert_close(self.llm(ids).logits, model.llm(ids).logits, rtol=0, atol=0)

    def test_pinned_snapshot_guards(self):
        spec = self.spec["llm"]
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            resolve_checkpoint(dict(spec, sha256="0" * 64), self.root / "llm")
        with self.assertRaisesRegex(ValueError, "configuration"):
            resolve_checkpoint(dict(spec, config={}), self.root / "llm")
        with self.assertRaisesRegex(ValueError, "commit hash"):
            resolve_checkpoint(dict(spec, revision="main", repo="local/test"))
        with self.assertRaisesRegex(ValueError, "file name"):
            resolve_checkpoint(dict(spec, filename="../outside.bin"), self.root / "llm")

    def test_reject_bad_rope_and_missing_parameters(self):
        path = self.root / "invalid.bin"
        torch.save({self.legacy_key: torch.ones_like(self.llm.model.rotary_emb.inv_freq)}, path)
        with self.assertRaisesRegex(ValueError, "RoPE"):
            _load_state(self.llm, path)
        torch.save({"wrong_key": torch.zeros(1)}, path)
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            _load_state(self.llm, path)

    def test_tokenizer_only_and_reconstruction(self):
        tokenizer = load_tokenizer({"vq": self.spec["vq"]}, vq_dir=self.root / "vq")
        image = torch.linspace(0, 1, 3 * 256**2).reshape(1, 3, 256, 256)
        codes = tokenizer.encode(image)
        self.assertEqual(codes.shape, (1, 256))
        self.assertEqual(tokenizer.vq_sha256, self.spec["vq"]["sha256"])
        with torch.inference_mode():
            reference_z, reference_codes = self.vq.encode(image)
            reference = self.vq.decode_code(reference_codes).clamp(0, 1)
            self.assertEqual(reference_z.shape, (1, 8, 16, 16))
            self.assertTrue(torch.equal(reference_codes, codes))
            self.assertTrue(torch.equal(reference, tokenizer.decode(codes)))

    def test_batched_prompt_order(self):
        model = LVMLite(self.llm, self.vq)
        prompt = torch.arange(2 * 768).reshape(2, 768)
        continuation = torch.arange(512).reshape(2, 256)
        expected = torch.cat((prompt, continuation), dim=1) + OFFSET
        with patch.object(model.llm, "generate", return_value=expected) as generate:
            output = model.generate_codes(prompt)
        self.assertTrue(torch.equal(output, continuation))
        kwargs = generate.call_args.kwargs
        self.assertTrue(torch.equal(kwargs["input_ids"], prompt + OFFSET))
        self.assertEqual(kwargs["max_new_tokens"], 256)
        self.assertTrue(kwargs["do_sample"])
        self.assertEqual(kwargs["top_k"], 100)
        self.assertEqual(kwargs["temperature"], 1.0)

    def test_real_generation_loop(self):
        # Make the tiny Llama repeat the last code deterministically. This
        # exercises the actual Transformers KV cache for 256 generation steps.
        llm = LlamaForCausalLM(LlamaConfig(**self.llm_config))
        with torch.no_grad():
            for parameter in llm.parameters():
                parameter.zero_()
            llm.model.norm.weight.fill_(1)
            for code in range(2):
                llm.model.embed_tokens.weight[OFFSET + code, code] = 1
                llm.lm_head.weight[OFFSET + code, code] = 1
        model = LVMLite(llm, self.vq)
        raw = torch.arange(2).reshape(2, 1).expand(-1, 768)
        output = model.generate_codes(raw, do_sample=False)
        self.assertTrue(torch.equal(output, raw[:, :256]))

    def test_no_silent_clipping_or_truncated_images(self):
        model = LVMLite(self.llm, self.vq)
        raw = torch.zeros((1, 768), dtype=torch.long)
        with patch.object(model.llm, "generate", return_value=raw + OFFSET):
            with self.assertRaisesRegex(ValueError, "stopped"):
                model.generate_codes(raw)
        invalid = torch.cat((raw + OFFSET, raw[:, :256]), dim=1)
        with patch.object(model.llm, "generate", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "Nonvisual"):
                model.generate_codes(raw)
        model.legacy_zero = True
        mixed = invalid.clone()
        mixed[:, -255:] = OFFSET + 17
        with patch.object(model.llm, "generate", return_value=mixed):
            result = model.generate_codes(raw)
            self.assertEqual(result[0, 0], 0)
            self.assertTrue((result[:, 1:] == 17).all())
            self.assertEqual((model.replaced_tokens, model.affected_images), (1, 1))
        mixed[:, -1] = OFFSET + 8192
        with patch.object(model.llm, "generate", return_value=mixed):
            with self.assertRaisesRegex(ValueError, "Nonvisual"):
                model.generate_codes(raw)
        with self.assertRaisesRegex(ValueError, "context window"):
            model.generate_codes(raw, num_images=2)
        with self.assertRaisesRegex(ValueError, "Nonvisual"):
            model.decode(raw[:, :256] + OFFSET)
        with self.assertRaisesRegex(ValueError, "floating-point"):
            model.encode(torch.full((1, 3, 256, 256), float("nan")))
