# Long video generation

For a five-frame prompt and eleven predicted frames, every clip requires 1,280 prompt tokens and 2,816 autoregressive samples. The optional `FastDecoder` preallocates one KV cache per call, reads only the populated prefix and uses PyTorch scaled dot-product attention. The base checkpoint and VQ decoder are shared. It supports the pinned dense Llama models with one prompt length per batch.

```python
import torch
from lvm_lite.fast_decode import FastDecoder

# model is a loaded LVMLite. frames is float RGB [batch, 5, 3, 256, 256] in [0, 1].
grids = torch.cat([model.encode(x) for x in frames.flatten(0, 1).split(4)])
prompt = grids.reshape(len(frames), -1)
decoder = FastDecoder(model, prefill_batch_size=4)
print(decoder.check(prompt[:1]))  # compare logits on three prefixes against Transformers
torch.manual_seed(42)
future = decoder.generate_codes(prompt, num_images=11, top_k=100, temperature=1.0)
pixels = torch.cat([model.decode(x) for x in future.reshape(-1, 256).split(4)])
future_frames = pixels.reshape(len(frames), 11, 3, 256, 256)
```

For the reference path, replace `decoder.generate_codes` with `model.generate_codes`. For a single clip use `model.generate_codes(prompt[:1], num_images=11)`. Both paths use the entire vocabulary for sampling. The fast path applies rotary embeddings before padding 100-wide heads to 104 and retains the original attention scale. Floating-point differences can change sampled videos even with a fixed seed. Record the backend, precision, batch size, seed and input order when reporting results.

## Memory and throughput

Start with one complete clip and check peak memory before increasing the batch. The approximate KV size is twice the layer count times the number of heads, padded head width, total sequence length, batch size and bytes per element. At 4,096 tokens per clip in FP16 or BF16, this gives

| Model | KV per clip | Example batch | KV for batch |
| --- | ---: | ---: | ---: |
| 1B | 0.6875 GiB | 64 | 44 GiB |
| 3B | 1.3203 GiB | 32 | 42.25 GiB |

Weights, activations, VQ decoding and allocator overhead require additional memory. These examples are estimates. Reduce the video batch size first if the cache exceeds available memory. Smaller `prefill_batch_size` bounds temporary prompt activations. Smaller encoder and decoder chunks bound VQ memory. Neither change shrinks the KV allocation.

For a long run, warm up on a representative prompt, synchronize CUDA before and after timing and report generated tokens per second as batch size times generated frames times 256 divided by elapsed seconds. Time preprocessing and metrics separately. Save completed batches with their sample IDs and configuration so an interruption does not require recomputing them.

## Early stopping and nonvisual tokens

By default, a nonvisual output raises an error. Setting `model.legacy_zero = True` enables the original evaluator's substitution of raw visual code zero **after** sampling. Inspect `model.replaced_tokens` and `model.affected_images`, both cumulative. This substitution never changes the next input during sampling.

If all rows reach EOS before the requested token count, including a single clip ending early, generation raises even in legacy mode. When only some rows finish early, Transformers pads those rows with token ID zero. The fast path uses the same rule. EOS and padding count as nonvisual outputs. Do not silently retry, discard or reseed failed clips in scored evaluations.
