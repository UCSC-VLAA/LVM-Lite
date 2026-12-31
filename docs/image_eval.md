# One-shot image evaluation

From a checkout with [checkpoint access](../README.md#checkpoint-setup), run either model on CUDA. These commands download the [MIT dataset](https://ade20k.csail.mit.edu/), retain the evaluation subset and score both tasks.

```bash
bash run.sh ade20k 1b
bash run.sh ade20k 3b
```

Append a path to an existing `ADEChallengeData2016` directory to reuse it. Each run needs new `outputs/<model>-ade20k-d` and `outputs/<model>-ade20k-g` directories. Compare `fid` in each `result.json` and multiply the segmentation `legacy_miou` by 100 for the README percentage.

## Manual setup

Install the [package](../README.md) with the metrics extra. The two ADE20K directions use a training pair and one query. A three-image prompt produces a fourth image. See the [results](results.md) for measured scores and unresolved discrepancies.

```bash
python -m pip install -e '.[metrics]'
python -m lvm_lite prepare --model 1b 3b --inception weights/inception.pth
```

## Prepare ADE20K validation

Obtain [ADEChallengeData2016.zip](https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip) from MIT under the [dataset terms](https://ade20k.csail.mit.edu/). Set `ADE` to a new directory. The extractor checks the archive hash and writes 2,000 validation pairs and two training demonstrations. For an already extracted full dataset, set `ADE` to its root and skip extraction.

```bash
export ADE="$PWD/data/ADEChallengeData2016"
python -m lvm_lite extract --archive ADEChallengeData2016.zip --root "$ADE"
python -m lvm_lite validate --root "$ADE"
```

Validation checks dimensions, original class IDs, coverage and the exact file bytes. Expect 150 foreground classes and 448,102,043 scored pixels. The default demonstrations match the appendix illustrations. The [protocol](protocol.md) explains their identification and the remaining uncertainty.

## Run a CPU smoke test

```bash
for model in 1b 3b; do
  python -m lvm_lite evaluate --model "$model" --task ade20k-d --root "$ADE" \
    --device cpu --offline --batch-size 1 --limit 1 --seed 42 \
    --output "outputs/smoke-$model"
done
```

One example checks the full generation and segmentation path. Omit `--limit` for all queries. Each run requires a fresh output directory. FID requires at least two pairs and should only be compared to a paper value at the matching sample count.

## Evaluate both directions

Use a CUDA-enabled PyTorch build on the evaluation host. Make the validated dataset, Hub cache and Inception file available there. This loop fixes the settings across models. For smaller devices reduce the batch size and record the change.

```bash
for model in 1b 3b; do
  for task in ade20k-d ade20k-g; do
    python -m lvm_lite evaluate --model "$model" --task "$task" --root "$ADE" \
      --device cuda --offline --legacy-zero --batch-size 64 --seed 42 --cache outputs/tokens \
      --inception weights/inception.pth --output "outputs/$model-$task"
  done
done
```

The default policy stops on any nonvisual token. The explicit `--legacy-zero` flag above reproduces the original postprocessing rule. After completing the entire sequence, map any generated IDs below 32,000 to visual code 0. The model still conditions on the sampled IDs. Check `replaced_tokens` and `affected_images` in each report. Incomplete sequences and out-of-range positive codes remain errors.

The cache shares encoded inputs across models. To prepare it in advance, use `python -m lvm_lite encode --task ade20k-d --root "$ADE" --device cpu --offline --cache outputs/tokens` and repeat for `ade20k-g`. A cache fixes the VQ codes produced on the original device. Floating-point differences across devices, batch size and sampling seed can affect outputs. Use a fresh cache to compare encoders.

| Output | Contents |
|---|---|
| `result.json` | Ordered queries, demonstration, sampling settings, checkpoint hashes, runtime and requested metrics |
| `generated_codes.npy` | One row of 256 unshifted visual IDs per query |
| `pred/` | Native-size raw-ID segmentation PNGs or 256 × 256 generated RGB PNGs |
| `confusion.npy` | Segmentation counts, ground truth on rows and prediction on columns |

Multiply `miou` by 100 for a percentage. For ADE20K, `legacy_miou` separately estimates the original evaluator's treatment of IDs 0 and 150. With `--inception`, ADE20K-D uses grayscale label FID and ADE20K-G uses RGB FID.

## Check saved predictions without resampling

The offline audit verifies the checkpoint identities, exact query order, prediction digest and visual code range. For segmentation it also recomputes both mIoU values from the confusion matrix. It requires a complete 2,000-query ADE20K run. It does not need model files.

```bash
python -m lvm_lite.replay --run outputs/1b-ade20k-d
```

To regenerate PNGs, load only the verified VQGAN. This example restores the first two predictions on CPU. Omit `--limit` and add `--inception weights/inception.pth` to recompute full-split FID. Decoding on different hardware may change a few pixel values, including palette decisions near ties. A replay decodes the stored codes and does not repeat sampling.

```bash
python -m lvm_lite.replay --run outputs/1b-ade20k-d --root "$ADE" \
  --offline --device cpu --limit 2 --output outputs/replay-1b-d
```

## Other splits

For [Cityscapes](https://www.cityscapes-dataset.com/) set `--root` to the parent of `leftImg8bit` and `gtFine`, with `train` and `val` city subdirectories in each. Use `cityscapes-d` or `cityscapes-g` and pass a fixed training filename via `--support`. Keep the original `*_gtFine_labelIds.png` files. Check that the validation count is 500 before comparing scores. The original Cityscapes demonstration remains unconfirmed.
