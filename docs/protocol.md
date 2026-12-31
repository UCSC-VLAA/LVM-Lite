# LVM-Lite evaluation protocol

This document defines a one-shot evaluation for 1B and 3B. The tables give **published comparison targets**. Report measured results separately with their checkpoint hashes, evaluation split, demonstration filenames and sampling settings.

## Sources and checkpoint selection

The reference values come from Xianhang Li's [dissertation](https://escholarship.org/uc/item/8nh81926), Chapter 4. [Table 4.1](https://escholarship.org/content/qt8nh81926/qt8nh81926_noSplash_fa199afcf74971644d545e922eb153e5.pdf#page=89) covers video prediction. [Tables 4.2 and 4.3](https://escholarship.org/content/qt8nh81926/qt8nh81926_noSplash_fa199afcf74971644d545e922eb153e5.pdf#page=90) cover segmentation and conditional image generation. [Table A.17](https://escholarship.org/content/qt8nh81926/qt8nh81926_noSplash_fa199afcf74971644d545e922eb153e5.pdf#page=161) defines the splits and counts. The [public preprint](https://openreview.net/pdf?id=J05un5MCT0#page=17) provides the architecture and evaluation settings in Appendix A. The table numbers here follow the dissertation.

[Table 4.6](https://escholarship.org/content/qt8nh81926/qt8nh81926_noSplash_fa199afcf74971644d545e922eb153e5.pdf#page=94) and [preprint Table 6](https://openreview.net/pdf?id=J05un5MCT0#page=9) repeat the UCF-101 and ADE20K targets for the 800 + 300 schedule, measured in ImageNet-equivalent epochs. This motivates selecting the following exports labeled for 300 epochs of sequence fine-tuning. The two models use the same visual tokenizer.

| Manifest | Export label | Layers | Heads | Hidden / FFN | Llama parameters | Weight SHA-256 prefix |
|---|---|---:|---:|---:|---:|---|
| [1B](../lvm_lite/configs/1b.json) | 800e → 300e | 22 | 16 | 2,048 / 5,504 | 1,277,782,016 | `4dd711af7b70` |
| [3B](../lvm_lite/configs/3b.json) | 877e → 300e, suffix 36000 | 26 | 32 | 3,200 / 8,640 | 3,478,902,400 | `c8c3c6e38439` |

**Checkpoint mapping remains provisional.** The 3B export's pretraining label differs from the table. Appendix Table A.15 lists 125,112 pretraining steps and 15,639 fine-tuning steps, which do not independently establish the selected exports' training history. The manifests pin the revisions, full file digests and configurations. Only the original run and export records can establish which weights produced each published row.

## ADE20K evaluation

Use the [ADEChallengeData2016 archive](https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip). Pair each JPEG in `images/{training,validation}` with the same-stem PNG in `annotations/{training,validation}`. Preserve single-channel label IDs 0–150. Evaluate all 2,000 validation queries in sorted filename order. A run on a subset is diagnostic only.

Run `python -m lvm_lite validate --root ADEChallengeData2016` before the full evaluation. The [validator](../lvm_lite/data.py) checks image and label dimensions, raw IDs and a SHA-256 digest over the unmodified bytes. It hashes the D and G support pairs in that order, followed by all validation pairs in numeric order, with the JPEG before the PNG in each pair.

### One demonstration per task

The command-line interface defaults to the following support filenames. Keep each pair fixed across all queries and both models. To override the choice, supply the same `--support` filename to both `encode` and `evaluate` for that task. Each prompt consists of the ordered demonstration pair followed by the query.

| Task | Support filename | Image 1 | Image 2 | Image 3 | Prediction |
|---|---|---|---|---|---|
| `ade20k-d` | `ADE_train_00006336.jpg` | Support RGB | Support mask | Validation RGB | Mask |
| `ade20k-g` | `ADE_train_00017378.jpg` | Support mask | Support RGB | Validation mask | RGB |

These pairs were identified by matching the colored mask panels in [Figure A.3, printed page 131](https://escholarship.org/content/qt8nh81926/qt8nh81926_noSplash_fa199afcf74971644d545e922eb153e5.pdf#page=157) to the official ADE20K annotations and checking the corresponding RGB panels against the training JPEGs. See also [preprint Figure 7](https://openreview.net/pdf?id=J05un5MCT0#page=18). This identifies the illustrated demonstrations. The original quantitative run logs would be needed to verify their use in every experiment.

When called directly with `support=None`, the [Python prompt loader](../lvm_lite/tasks/prompts.py) uses a separate deterministic fallback. It sorts the available training names, shuffles them with Python's `random.Random(42)` and takes the first. With all 20,210 training pairs, this selects `ADE_train_00000704.jpg`. The original shuffle depended on filesystem order. Record any fallback separately and keep the support choice fixed before scoring.

### Preprocessing and sampling

1. Resize each RGB image directly to 256 × 256 using Pillow bilinear interpolation. Resize raw mask IDs to the same size with nearest-neighbor interpolation, then apply the [151-row palette](../lvm_lite/palette.py). Divide RGB values by 255.
2. Encode each input with the FP32 VQGAN into a 16 × 16 grid. Concatenate the three grids in raster order and add 32,000 to each code. The 768-token prompt contains no beginning-of-sequence token or separators.
3. Sample 256 new tokens from the 40,192-entry vocabulary with top-k 100 and temperature 1.0. Reject incomplete sequences. Strict mode rejects all IDs outside 32,000–40,191. For historical comparison, `--legacy-zero` changes only generated IDs below 32,000 to 32,000 after sampling. It records affected token and image counts. Subtract the offset, decode only the generated grid, then clamp the output to [0, 1].
4. Record the PyTorch seed, batch size, precision, device and library versions. The evaluation default is seed 42. The historical sampling seed is unknown. Changing the batch size, device or precision can change the samples.

### Scoring

**ADE20K-D.** Multiply the decoded RGB values by 255 in floating point. Assign each pixel to its nearest palette entry by squared Euclidean distance. Break ties by the lowest ID. IDs 7 and 49 share the color (140, 140, 140), so exact ties select 7. Resize the predicted labels to the annotation's native dimensions with nearest-neighbor interpolation and save a single-channel uint8 PNG.

Accumulate one 151 × 151 confusion matrix over the split, with ground truth on rows and predictions on columns. For each class, divide the diagonal count by the row total plus the column total minus that diagonal count. The [scorer](../lvm_lite/tasks/ade.py) reports two means as fractions. Multiply by 100 to report percentages.

- `legacy_miou` reconstructs how raw IDs interact with a [150-class evaluator](https://detectron2.readthedocs.io/en/latest/_modules/detectron2/evaluation/sem_seg_evaluation.html). Restrict both axes to IDs 0–149, including void 0, and average over classes with a positive ground-truth row sum in that submatrix. This is a candidate historical comparison because the original evaluator version is unknown.
- `miou` ignores ground-truth row 0, keeps predictions of 0 on valid pixels as misses, and averages over IDs 1–150 with nonzero union. Pixel accuracy divides correct foreground predictions by all nonvoid ground-truth pixels. Always identify the convention alongside the value.

**ADE20K-G.** Convert the generated 256 × 256 RGB output to uint8 by multiplying by 255 and truncating. Save each image as a lossless PNG.

**FID.** For D compare the predicted raw-ID PNGs with the original annotation PNGs. For G compare the generated PNGs with the original validation JPEGs. Load both sets as RGB at native resolution. In particular, D uses grayscale ID values replicated across channels, without applying the prompt palette. Pass `--inception` to request FID. The [metric implementation](../lvm_lite/tasks/metrics.py) verifies the Inception weights, uses torch-fidelity's `inception-v3-compat` 2,048-dimensional features and computes Fréchet distance in float64 with a factorized covariance calculation. Subset FID depends strongly on sample count.

## Comparison targets and coverage

Higher mIoU and Inception Score (IS) are better. Lower FID and Fréchet Video Distance (FVD) are better. A matching architecture or a successful forward pass alone cannot establish a reproduction.

| Image task | Validation samples | Metric | 1B target | 3B target |
|---|---:|---|---:|---:|
| ADE20K-D | 2,000 | mIoU (%) | 0.9 | 0.7 |
| ADE20K-D | 2,000 | Mask FID | 233.9 | 92.8 |
| ADE20K-G | 2,000 | RGB FID | 42.4 | 39.7 |
| Cityscapes-D | 500 | mIoU (%) | 8.9 | 10.3 |
| Cityscapes-G | 500 | RGB FID | 85.3 | 84.1 |

Cityscapes uses `leftImg8bit` RGB images and native `gtFine_labelIds` masks. The segmentation scorer uses L1 palette distance and the 19 evaluated classes. Pin the demonstration filename when comparing runs. The original Cityscapes demonstration remains unconfirmed.

The following table lists paper targets. See the [UCF-101 runner](video_eval.md) for video evaluation. See the [Kinetics-600 listing discrepancy and Something-Something V2 split checks](video_splits.md). The [UCF-101 preparation tools](ucf_clips.md) can reconstruct the sample list and draw repeatable clips. ImageNet-1K requires matching condition generators for masks, relative depth and edges. Video prediction requires a matching clip list, temporal sampling and video feature extractors. The reference protocol uses five observed frames and eleven predicted frames at 256 × 256. The separate 256-clip UCF-101 comparison uses a different sample set.

| Additional task | Split | Metric | 1B target | 3B target |
|---|---|---|---:|---:|
| ImageNet-1K mask → RGB | Validation 50,000 | FID / IS | 57.1 / 17.1 | 42.3 / 24.1 |
| ImageNet-1K depth → RGB | Validation 50,000 | FID / IS | 43.3 / 24.2 | 31.9 / 33.7 |
| ImageNet-1K edge → RGB | Validation 50,000 | FID / IS | 43.5 / 27.1 | 33.7 / 35.6 |
| UCF-101 | Test 3,783 | FVD-16 / IS | 222.7 / 34.9 | 188.2 / 33.8 |
| Something-Something V2 | Validation 24,777 | FVD-16 | 165.3 | 138.9 |
| Kinetics-600 | Validation 31,593 | FVD-16 | 180.9 | 166.3 |

## Implementation checks

With the same randomly initialized full-size VQGAN state on CPU, the adapted tokenizer strictly loaded all 277 state entries. Its raw codes, quantized vectors and decoded pixels matched the original implementation bit for bit on a 256 × 256 test image. [Offline tests](../tests/test_model.py) also check the two parameter counts, weight loading, input validation and a batched 256-step generation loop with a tiny deterministic Llama. These checks establish implementation behavior on the fixtures. Historical benchmark equivalence requires independent evaluation.
