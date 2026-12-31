# LVM-Lite acknowledgments and third-party notices

This inference and evaluation package accompanies *LVM-Lite: Training Large Vision Models with Efficient Sequential Modeling* by Xianhang Li, Hongru Zhu, Sucheng Ren, Linjie Yang, Peng Wang, Heng Wang, Xiaohui Shen, Qing Liu and Cihang Xie. See the [WACV 2026 program](https://wacv.thecvf.com/Conferences/2026/AcceptedPapers) and [evaluation references](docs/protocol.md).

## License scope

The original source code in this project is licensed under the [Apache License, Version 2.0](LICENSE). Model checkpoints, tokenizer weights, evaluation networks and datasets are separate resources. This project does not grant redistribution rights for those files.

## Adapted source code

The following components retain their upstream copyright notices. The [Apache License, Version 2.0](LICENSE) applies to the upstream material identified here.

- [VQGAN inference](lvm_lite/vqgan.py) derives from [Hugging Face Open-MUSE's Taming VQGAN](https://github.com/huggingface/open-muse/blob/main/muse/modeling_taming_vqgan.py). Copyright 2023 The Taming Transformers Authors and The HuggingFace Inc. team. This adaptation keeps the attention-free encoder, decoder and checkpoint parameter names. It replaces the configuration mixins with a dataclass, uses direct codebook lookup, and removes training losses and unused architectures.
- [ADE20K colors](lvm_lite/palette.py) and the Cityscapes colors in [prompt preparation](lvm_lite/tasks/prompts.py) derive from [TensorFlow DeepLab's dataset color maps](https://github.com/tensorflow/models/blob/master/research/deeplab/utils/get_dataset_colormap.py). Copyright 2018 The TensorFlow Authors. The adaptation retains the task-specific tables and maps native class IDs to RGB for image prompts.

- [FVD-16](lvm_lite/fvd.py) implements the [Google Research FVD protocol](https://github.com/google-research/google-research/tree/master/frechet_video_distance) (Copyright 2026 The Google Research Authors) with the [DeepMind I3D architecture](https://github.com/google-deepmind/kinetics-i3d) (Copyright 2017 Google Inc.). This PyTorch adaptation reads numerical weights from the separately downloaded [Kinetics-400 checkpoint](https://tfhub.dev/deepmind/i3d-kinetics-400/1).

## External software, checkpoints and data

The package uses [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [Accelerate](https://github.com/huggingface/accelerate), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) and [Safetensors](https://github.com/huggingface/safetensors). Image metrics use [torch-fidelity](https://github.com/toshas/torch-fidelity) and its separately downloaded Inception network. Each dependency retains its own terms.

Video inference uses Decord, OpenCV, Pillow and imageio-ffmpeg. The demo uses FastAPI and Uvicorn. The [C3D scorer](docs/video_is.md) uses a separately downloaded TGANv2 UCF-101 detector. Obtain the detectors and data under the terms of the original providers.

The checkpoint manifests describe external files. The VQGAN export records `amused/vqgan-f16-8192-laion` in its configuration. That field alone establishes neither weight identity nor permission to redistribute the tokenizer. Use checkpoints only under the terms provided by their respective owners.

Obtain [ADE20K](https://ade20k.csail.mit.edu/) and [Cityscapes](https://www.cityscapes-dataset.com/) from their providers under their respective terms. The [UCF-101](https://www.crcv.ucf.edu/research/data-sets/ucf101/) tools use the original recognition splits and optionally Decord and FFmpeg. See [additional video metadata](docs/video_splits.md) for the Kinetics-600 and Something-Something V2 providers. This repository contains no benchmark images, videos, annotations or trained weights.
