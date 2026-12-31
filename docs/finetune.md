# Adapt video prediction to your clips

This optional LoRA example trains low-rank updates to the query and value projections in every Llama layer. Both the Llama checkpoint and VQGAN stay frozen. Use separate training and validation clips, and report adapted results separately from the original model's benchmarks.

## Offline CPU check

From the repository root with the package installed, run

```bash
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p 'test_finetune.py' -v
```

These tests use a miniature random Llama, a toy image tokenizer and synthetic frames. They check the loss against Transformers, verify a decreasing loss on a repeated sequence, save and reload an adapter, and reject mismatched or malformed weights. No real checkpoints or video downloads are needed.

## Train a small adapter

Install the video dependencies used by the frame reader. OpenCV resizes every frame and Decord reads video files.

Create `train.jsonl` with one clip per line. Each `path` is relative to the manifest and can point to a folder of ordered frames or a supported video file. Name files in image folders with zero-padded numbers because the reader sorts filenames lexicographically. Indices are zero-based and strictly increasing. With five prompt frames, each example below has one supervised future frame.

```jsonl
{"path":"clips/walk","indices":[0,1,2,3,4,5]}
{"path":"clips/run.mp4","indices":[0,2,4,6,8,10]}
```

Start with a small number of steps to check your inputs. Replace the checkpoint directories with your local copies. The CLI requires a fresh output path.

```bash
python -m lvm_lite.finetune --model 1b --device cuda \
  --offline --llm-dir checkpoints/1b --vq-dir checkpoints/vq \
  --manifest train.jsonl --prompt-frames 5 --steps 2 --seed 42 \
  --rank 8 --alpha 16 --lr 0.0001 --gradient-checkpointing \
  --output adapters/walk-1b.safetensors
```

For 3B, change both the model name and the Llama checkpoint path. CPU training uses FP32 and can be slow for full checkpoints. Start with a short clip and `--device cpu --steps 1` for an integration check. The optional gradient checkpointing flag trades extra computation for lower activation memory. For five observed and eleven predicted frames, select sixteen indices per clip.

Each step uses one clip. Training shuffles the manifest with the given seed and cycles through it as needed. The final JSON line gives the step count, last training loss and adapter SHA-256. The loss is measured before the last update. Evaluate on held-out clips to decide when to stop. This example saves only the final adapter and excludes optimizer state.

## Use the adapter

```python
from pathlib import Path

import torch
from PIL import Image
from lvm_lite.__main__ import model_spec
from lvm_lite.finetune import load_adapter
from lvm_lite.model import load_model
from lvm_lite.video_io import read_frames

model = load_model(
    model_spec("1b"), device="cuda", offline=True,
    llm_dir="checkpoints/1b", vq_dir="checkpoints/vq",
)
load_adapter(model, "adapters/walk-1b.safetensors")
frames = read_frames(Path("clips/held-out"), [0, 1, 2, 3, 4])
pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
torch.manual_seed(42)
prediction = model.generate(pixels.unsqueeze(0), num_images=1)[0, 0]
rgb = prediction.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
Image.fromarray(rgb).save("prediction.png")
```

Use `load_adapter(model, path, expected_sha256=digest)` to verify the file against a trusted SHA-256. The loader checks the format, both base checkpoint digests, tensor names, shapes, dtypes and merged values. It adds each scaled update to the model in memory. The original checkpoint files stay unchanged. Reload the base to switch adapters or return to baseline inference.

## Train from precomputed codes

Use `train_adapter` directly to skip repeated video decoding and VQ encoding. Supply an iterable of batches from the same verified tokenizer. Every batch contains complete clips of equal length as an integer tensor `[batch, frames * 256]` with raw codes from 0 through 8191. Start with a fresh base model.

```python
from lvm_lite.finetune import train_adapter

# Here codes contains [number_of_clips, 16, 256] precomputed visual codes.
batches = (clip.reshape(1, -1).long() for clip in codes)
result = train_adapter(
    model, batches, "adapters/train.safetensors",
    prompt_frames=5, rank=8, alpha=16, lr=1e-4,
    gradient_checkpointing=True,
)
print(result)
```

The loss uses teacher forcing with the normal 32,000 offset and full vocabulary. All prompt tokens are visible as context. Only future tokens contribute to cross entropy, starting with the first token after the prompt. Training restores the frozen base before returning. Use `load_adapter` to apply the saved update when ready.
