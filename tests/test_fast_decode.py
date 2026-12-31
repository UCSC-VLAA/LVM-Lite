"""Offline dynamic KV cache tests against Transformers, including 100-wide heads."""

from unittest import TestCase
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lvm_lite.fast_decode import FastDecoder, _Cache, _sample
from lvm_lite.model import OFFSET, LVMLite


def _make(width=8, heads=2, layers=1):
    config = LlamaConfig(
        vocab_size=40_192,
        hidden_size=width * heads,
        intermediate_size=width * heads * 2,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=4096,
        pad_token_id=0,
        eos_token_id=2,
        rms_norm_eps=1e-6,
    )
    llm = LlamaForCausalLM(config).eval()
    return LVMLite(llm, torch.nn.Linear(1, 1))


class FastDecoderTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(47)

    @torch.inference_mode()
    def test_padded_and_unpadded_logits(self):
        for head in (100, 128):
            with self.subTest(head=head):
                model = _make(width=head, heads=2, layers=2)
                raw = torch.randint(8192, (3, 256))
                decoder = FastDecoder(model, prefill_batch_size=2)
                stats = decoder.check(raw)
                self.assertLess(stats["max_abs"], 2e-5)
                self.assertEqual(stats["greedy_agreement"], 1)
                # Cached future positions must never enter the attention softmax.
                ids = raw + OFFSET
                cache = _Cache(model.llm, 3, 260)
                for k, v in cache.kv:
                    k.fill_(float("nan"))
                    v.fill_(float("nan"))
                cache.prefill(ids, 2)
                for _ in range(3):
                    token = torch.randint(40_192, (3, 1))
                    logits = cache.step(token, ids.size(1))
                    ids = torch.cat((ids, token), 1)
                    ref = model.llm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
                    torch.testing.assert_close(logits, ref, rtol=1e-4, atol=2e-5)

    def test_greedy_generation_and_legacy_policy(self):
        model = _make()
        with torch.no_grad():
            for p in model.llm.parameters():
                p.zero_()
            model.llm.model.norm.weight.fill_(1)
            for code in (0, 1):
                model.llm.model.embed_tokens.weight[OFFSET + code, code] = 1
                model.llm.lm_head.weight[OFFSET + code, code] = 1
        raw = torch.arange(2).reshape(2, 1).expand(-1, 256)
        decoder = FastDecoder(model)
        torch.testing.assert_close(decoder.generate_codes(raw, do_sample=False), raw)
        with torch.no_grad():
            model.llm.lm_head.weight[13, 0] = 2
            model.llm.model.embed_tokens.weight[13, 1] = 1
        # First ID is 13, followed by visual ID 1. Mapping early would feed 0.
        with self.assertRaisesRegex(ValueError, "Nonvisual"):
            decoder.generate_codes(raw, do_sample=False)
        model.legacy_zero = True
        codes = decoder.generate_codes(raw, do_sample=False)
        self.assertEqual(codes[0, 0], 0)
        self.assertTrue((codes[:, 1:] == 1).all())
        self.assertEqual((model.replaced_tokens, model.affected_images), (1, 1))

    def test_eos_and_context_checks(self):
        model = _make()
        model.legacy_zero = True
        decoder = FastDecoder(model)
        raw = torch.zeros(1, 256, dtype=torch.long)
        with patch("lvm_lite.fast_decode._sample", return_value=torch.tensor([[2]])):
            with self.assertRaisesRegex(ValueError, "stopped"):
                decoder.generate_codes(raw)
        with self.assertRaisesRegex(ValueError, "context"):
            decoder.generate_codes(raw, num_images=16)
        with self.assertRaisesRegex(ValueError, "Nonvisual"):
            decoder.generate_codes(raw + OFFSET)

    def test_topk_keeps_ties_and_full_vocabulary(self):
        logits = torch.tensor([[9.0, 1.0, -2.0, 1.0]])
        with patch(
            "torch.multinomial", return_value=torch.zeros((1, 1), dtype=torch.long)
        ) as sample:
            _sample(logits, 2, 2.0, True)
            expected = torch.tensor([[4.5, 0.5, -torch.inf, 0.5]]).softmax(-1)
            torch.testing.assert_close(sample.call_args.args[0], expected)
