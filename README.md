# LVM-Lite

Evaluation code for [LVM-Lite: Training Large Vision Models with Efficient Sequential Modeling](https://openreview.net/pdf?id=J05un5MCT0).

## Results

| Model | UCF-101 FVD-16 ↓ | IS ↑ | ADE20K RGB FID ↓ | Mask FID ↓ | mIoU (%) ↑ |
|:------|-----------------:|-----:|-----------------:|-----------:|-----------:|
| 1B | 192.10 | 46.60 | 43.46 | 96.72 | 0.704 |
| 3B | 163.61 | 46.14 | 39.13 | 92.31 | 0.757 |

Measured on one H100 NVL with the [pinned checkpoints](lvm_lite/configs). [UCF-101](docs/video_eval.md) uses all 3,783 split 1 test clips, with 5 input frames and 11 predictions. [ADE20K](docs/results.md) uses 2,000 validation images per task and reports `legacy_miou × 100`.

## Checkpoint setup

Use Linux x86-64, Python 3.12 and a CUDA GPU. You need access to [1B](https://huggingface.co/Xianhang/ablation_lvm1B_from800e_ft_300e_correct) or [3B](https://huggingface.co/Xianhang/ablation_from877e_ft_lvm3B_all_data_300e_correct_36000) and the [shared VQGAN](https://huggingface.co/Xianhang/vqgan_8192_laion_from_mused). The launcher installs dependencies on first use. Sign in once if needed.

```bash
bash run.sh login
```

## Evaluate

Run from the repository root. Replace `3b` with `1b` to switch models. Each command downloads its dataset and scoring networks, then writes `result.json` under `outputs/` for each task.

```bash
# Video prediction. Requires libarchive and 30 GB free.
bash run.sh ucf101 3b

# Image generation and segmentation
bash run.sh ade20k 3b
```

Rerun the UCF-101 command to resume. For an existing ADE20K dataset, append the path to `ADEChallengeData2016`.

Video batches contain 64 clips for 1B and 32 for 3B. Image batches contain 64 samples. For smaller GPUs, prefix a command with `LVM_BATCH_SIZE=4`. Changing the batch size or hardware can change the samples.

[Video options](docs/video_eval.md) · [Image options](docs/image_eval.md) · [Demo](docs/demo.md) · [LoRA](docs/finetune.md) · [Citation](CITATION.cff) · [Apache-2.0 code](LICENSE) · [Weights and data terms](NOTICE.md)
