# UCF-101 video prediction

Evaluate the two candidate LVM-Lite checkpoints against the [published video results](protocol.md). Use split 1 of UCF-101, one clip per test video. The default run covers all 3,783 videos in their official order. The paper also contains a 256-clip comparison to a different baseline. It uses a different sample set.

## Paper reference

| Model | Paper FVD-16 ↓ | Paper IS ↑ |
| --- | ---: | ---: |
| 1B | 222.7 | 34.9 |
| 3B | 188.2 | 33.8 |

See the [release results](../README.md#results) for the full-split measurements. The shortcuts below use CUDA, download missing inputs and resume from `outputs/ucf101/<model>/`.

```bash
bash run.sh ucf101 1b
bash run.sh ucf101 3b
```

Compare `metrics.fvd16` and `metrics.is10` in each `result.json`. The batch sizes are 64 for 1B and 32 for 3B. If you set `LVM_BATCH_SIZE` for a smaller GPU, start in a fresh output directory.

## Prepare on CPU

Use the [launcher](../README.md) from a checkout. The example below downloads the original 6.93 GB RAR from UCF and the split ZIP. It uses the libarchive runtime to extract only test videos. The Python package `libarchive-c` is installed with the video extra. If libarchive is unavailable, extract the archive yourself under the work directory as `UCF-101/<class>/<video>.avi` and rerun. The downloader verifies the original archive and all selected file bytes. Existing videos must match the official files.

```bash
bash run.sh benchmark --work data/ucf101 --download --prepare-only --device cpu
```

The preparation step verifies the weights by SHA-256 without generating any tokens. To use a specific Hub cache, set `HF_HOME` before preparation and point to the same cache for evaluation. For a fresh GPU rental, copy the work directory and the checkpoint cache in advance if possible. Do not copy a credential file to a shared machine.

| Location under the work directory | Purpose |
| --- | --- |
| `splits.zip` | Official [split ZIP](ucf101.md) |
| `UCF-101/` | Original class directories with all test videos |
| `test01.txt`, `files.sha256` | Ordered relative paths and individual AVI digests |
| `clips.json` | Length and all 16 frame indices per video, [sampler details](ucf_clips.md) |
| `i3d.tar.gz`, `c3d.pt` | Verified [I3D](fvd.md) and [C3D](video_is.md) checkpoints |

If everything is local, point `--root` to a different extracted folder or `--archive` to the original RAR. Use `--split` to specify a local split ZIP. In offline mode the work directory must already contain both metric checkpoints. To use a local Llama export, run one size at a time with `--model 1b --llm-dir checkpoints/1b --vq-dir checkpoints/vq --offline`, then use the matching 3B arguments. The same flags work with `--prepare-only`.

## Run or resume

```bash
# Debug a few clips. One clip checks generation but cannot produce a distance.
bash run.sh benchmark --work data/ucf101 --offline --model 1b --device cuda \
  --limit 2 --batch-size 2 --output outputs/debug

# Full split with fixed batch sizes on a single H100.
bash run.sh benchmark --offline --device cuda --model 1b --batch-size 64 \
  --output outputs/ucf101
bash run.sh benchmark --offline --device cuda --model 3b --batch-size 32 \
  --output outputs/ucf101
```

With at least 70 GiB of free CUDA memory the defaults select these same sizes. Otherwise the fallback is one video per batch. Reduce `--batch-size` to fit your accelerator and `--metric-batch` for smaller detector batches. [Memory estimates](fast_decode.md) cover the KV cache. CPU inference works for debugging but can be very slow. Set `--workers` for CPU video reading and JPEG conversion.

After an interruption, rerun the same command. The evaluator hashes each batch's completed codes and feature file before committing its JSON marker. Reuse requires the same settings and passing file checks. If files are missing or corrupt, investigate before continuing. Use a fresh output directory for a different limit, protocol, device, batch size or checkpoint. Keep one writer per directory.

## What is scored

1. Read the selected frames with Decord 0.6.0 and resize RGB frames to 256 × 256 with OpenCV bilinear interpolation. A single NumPy RandomState seeded with 42 draws clip positions in official order. The manifest hash is `d9faf3fb911edbc1fa531c8791e8eae38b3ff8760f169ec29e7f0ee3b6366e46`.
2. Only the first five frames enter the model. Encode them with the FP32 VQGAN. Pass 1,280 shifted tokens with no BOS separator and sample exactly 2,816 tokens, top-k 100 and temperature 1.0. The Torch seed for each batch is 42 plus the zero-based first row. A full run generates 10,652,928 tokens per scale. Each new run compares cached logits against the Transformers forward pass on the first unprocessed clip.
3. After sampling, substitute code zero for nonvisual IDs using the historical convention. Count affected frames and tokens. Decode the **entire** 16-frame sequence with VQGAN, including the five prompt grids. Keep true video frames for the real reference. Both clips go through a Pillow JPEG quality 95 round trip. This matches the intermediate files used in the original video evaluation. MP4 compression never enters scoring.
4. Accumulate all 400-dimensional I3D logits and 101-dimensional C3D logits in order, including the last partial batch. Compute [FVD-16](fvd.md) once over the full split with the Google protocol. The optional `--fvd-protocol stylegan-v` changes both preprocessing and covariance. Report [IS](video_is.md) as a mean over ten shuffled groups with population standard deviation, plus a separately labeled single-group diagnostic. For fewer than ten samples only the single-group score is available. Singleton runs omit distribution metrics.

The original worker seeds, exact detector builds, grouping convention and checkpoint-to-table mapping remain unconfirmed. Changing one of these can shift scores. A debug subset is not comparable to full-split targets.

## Inspect a result

Run directories are named `1b` and `3b`. Each has `settings.json`, parity diagnostics, and a final `result.json`. Files beginning with a five-digit row number hold a batch's `.json` marker, `.npz` logits and `.npy` unshifted visual grids of shape `[batch,16,256]`. Preserve all three for resuming. Code and score arrays contain no serialized Python objects.

```bash
# Recompute the distribution scores using only settings, markers and saved logits.
bash run.sh benchmark --rescore outputs/ucf101/1b

# Verify code hashes as well, then replay row 1200 with the VQGAN alone.
bash run.sh benchmark --rescore outputs/ucf101/1b --check-codes
bash run.sh benchmark --render outputs/ucf101/1b --index 1200 \
  --device cpu --offline --mp4 outputs/row-1200.mp4
```

The replay displays the 16 decoded grids before JPEG conversion at 6 fps. Recomputing the metrics from logits checks aggregation and file integrity. It does not regenerate clips or rerun the detectors.

## Check sensitivity to a 2,048-clip cap

The [StyleGAN-V presets](https://github.com/universome/stylegan-v/blob/3fecd69c602e1cda204357201461c0fb0a634909/src/metrics/metric_main.py) include `fvd2048_16f` and `isv2048_ucf`. This motivated a diagnostic after observing the 1B full-split results. We fixed the same check for 3B before scoring its complete split. The check isolates the effect of restricting a run to its first 2,048 entries. It keeps the existing feature extraction protocol and uses the original test-list order. It does not implement a second detector or recreate every detail of the StyleGAN-V dataset loader.

```bash
bash run.sh benchmark --rescore outputs/ucf101/1b --check-codes \
  --work data/ucf101 --diagnose-2048
```

This reads the verified `clips.json` and the completed run. It prints the full metrics first and a separate `prefix_diagnostic` object without changing the run or sampling again. The official list groups videos by action, so the first 2,048 cover only **54 of 101 classes**. The uncertainty reflects both sample count and class composition. The exact historical sample list and evaluation command are unavailable. Report the complete test set as the primary measurement. Keep the 2,048-clip diagnostic and the paper's separate 256-clip experiment distinct.
