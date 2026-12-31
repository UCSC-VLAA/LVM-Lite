# ADE20K validation run

The comparison uses the [preprint](https://openreview.net/pdf?id=J05un5MCT0) and the [dissertation](https://escholarship.org/uc/item/8nh81926) as references. See the [protocol](protocol.md) for table numbers and preprocessing. D predicts segmentation labels and G predicts RGB. Each run covers the same 2,000 validation images. The delta is measured minus published. Lower FID is better.

| Run | Metric | Paper | Measured | Measured − paper |
| --- | --- | --- | --- | --- |
| 1B D | mIoU (%) | 0.9 | 0.704 | -0.196 pp |
| 1B D | Mask FID | 233.9 | 96.723 | -137.177 |
| 1B G | RGB FID | 42.4 | 43.464 | +1.064 |
| 3B D | mIoU (%) | 0.7 | 0.757 | +0.057 pp |
| 3B D | Mask FID | 92.8 | 92.305 | -0.495 |
| 3B G | RGB FID | 39.7 | 39.134 | -0.566 |

The comparison uses the reconstructed historical mIoU convention. The foreground-only mIoU values are 0.676% for 1B and 0.727% for 3B. Each confusion matrix includes 487,666,546 pixels, of which 448,102,043 have foreground labels. The reported percentages use dataset-wide confusion matrices.

## Interpreting the discrepancies

Both RGB FIDs are within 1.1 points of the reference values. The 3B mask FID differs by 0.495 points. The 1B mask FID differs substantially from the published value. To check the implementation, we also scored the same 2,000 generated masks and reference PNGs through the original `torch_fidelity.calculate_metrics` API at batch size 1. It returned 96.722350, versus 96.723271 with the package. The absolute difference is 0.000921. This rules out the new covariance implementation as an explanation for the large gap on these saved PNGs.

The checkpoint revisions are candidates. The original evaluation scripts contain multiple assignments to checkpoint names. They shuffled training filenames in filesystem order. We fixed the illustrated demonstrations before scoring. They may differ from those used for the quantitative tables. The original sampling state is unavailable. These measurements describe one run and cannot establish historical equivalence.

## How this run was produced

- Code snapshot `fe3ef4a2d4cb29ef4fdba1d6ded9047e976d210f`. The run coordinator called the same `evaluate` function as the [CLI](../README.md) and recorded additional provenance. Both models use the pinned [1B](../lvm_lite/configs/1b.json) and [3B](../lvm_lite/configs/3b.json) manifests and the same verified VQGAN.
- NVIDIA H100 NVL, Python 3.12.3, PyTorch 2.8.0+cu128, Transformers 4.57.6, NumPy 2.3.5, Pillow 12.2.0 and torch-fidelity 0.3.0. The direct torch-fidelity check used SciPy 1.15.3 for compatibility with its legacy `sqrtm` call. The package uses NumPy SVD.
- FP16 Llama and FP32 VQGAN. Batch size 64, PyTorch seed 42 reset for each task, top-k 100 and temperature 1.0. Each prompt contains 768 tokens and each response contains 256. VQ grids are shared across model sizes.
- D uses `ADE_train_00006336.jpg` and G uses `ADE_train_00017378.jpg`. The input digest, including the demonstration pairs, is `06acf1e628d6dcf765a8a4536ff860a82e15c12059a4fbbe97ca1fb6b20c4379`.
- The initial strict 1B run stopped on a nonvisual ID. All reported runs start from the beginning with `--legacy-zero`. After sampling, the historical evaluator maps generated IDs below 32,000 to visual code 0. Each run generates 512,000 tokens. No query is dropped or resampled.

| Run | Queries | Replaced tokens | Affected images | Evaluation time (s) |
| --- | --- | --- | --- | --- |
| 1B D | 2,000 | 18 | 17 | 171.2 |
| 1B G | 2,000 | 46 | 46 | 194.6 |
| 3B D | 2,000 | 0 | 0 | 847.7 |
| 3B G | 2,000 | 2 | 2 | 850.2 |

Times include generation, decoding and scoring. They exclude model loading, setup and precomputed input grids. The 1B G run overlapped a separate metric check.

## Verification

| Run | Generated codes SHA-256 |
| --- | --- |
| 1B D | `87dc013694c2863e1c5ad0db426bddfb0aba44e86168b951cc929395f5cfe1f1` |
| 1B G | `8f0b94150122a8b9b633b552cf1d594dc88c95ef9459f9645267b54d95909122` |
| 3B D | `d7547e18888574dd3a302bd0f5e4fb4edab24ecfe4376c7dc01bd8d61c610fdc` |
| 3B G | `c3c5eb84e41e1e5c021bd9d2f184eea4bf9d4a5f74db675794aa79de58a50e1d` |

The checksums identify the original `generated_codes.npy` files. New draws may differ. The [replay command](image_eval.md#check-saved-predictions-without-resampling) checks their integrity and can restore predictions without either Llama checkpoint. An offline CPU audit of the saved confusion matrices reproduces both IoU variants. Decoding the first two 1B examples on CPU changed at most one intensity unit per RGB channel and changed 408 of 531,696 mask labels relative to GPU decoding. Reported scores use the original H100 outputs.

No video, ImageNet or Cityscapes scores are reported here. See [UCF-101](ucf_clips.md) and [other validation metadata](video_splits.md) for split checks.

See [the 1B segmentation audit](mask_fid.md) for controls and interpretation.
