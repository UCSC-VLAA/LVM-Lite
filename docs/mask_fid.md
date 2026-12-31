# ADE20K-D 1B discrepancy

The published 1B mask FID is **233.9** in [Table 3 and Table 6](https://openreview.net/pdf/efdde62bbd39ef435017a63b44b21f199d392151.pdf#page=7). The new 2,000-image run measured **96.7233**. The archived direct torch-fidelity call on the new PNGs, using batch size 1, measured **96.7224**. It agrees with the package within 0.001. This check concerns the new predictions only. We have no record of the exact historical scoring directory.

## What we checked

- Both new segmentation reports list all 2,000 ADE validation filenames in numerical order. Their saved prediction grids match the recorded SHA-256 digests. Recomputing the historical mIoU from the confusion matrices gives 0.70378% for 1B and 0.75708% for 3B.
- The two palettes agree in all 151 RGB entries. A synthetic support mask yielded equal input values in all 196,608 channels and spatial positions combined. The historical signed-byte RGB conversion runs on Pillow 10.2. Pillow 12.2 rejects that call, so we checked the same bytes with an explicit RGB reader on 12.2.
- The two orders of nearest-neighbor resizing and nearest-color classification agreed on 310,070 synthetic output pixels across three target resolutions on CPU. Both the historical paletted PNG and the new grayscale PNG recovered the same raw labels and the same RGB values for every ID from 0 through 150 on Pillow 10.2 and 12.2. These tests do not cover every possible historical runtime or source file.

## What could distinguish the runs

1. Recover the historical job ID, checkpoint revision, training step and demonstration. The archived segmentation script overwrites the selected model repeatedly and ends on a 3B baseline. None of its four active 1B assignments names the candidate export in the 1B manifest. The stored script cannot identify the weights behind the 1B paper row. Its first logged segmentation panel includes the demonstration. The old code seeded Python's shuffle but used filesystem-dependent input order. The new run explicitly selects `ADE_train_00006336.jpg` from the paper's illustration.
2. Recover the exact scored file lists or old predictions. The historical scorer discovered masks for mIoU using top-level PNGs. Its FID call also searched nested folders and included JPEGs. It did not assert 2,000 matched pairs. Compare names, counts, modes and per-file digests first. If the original masks survive, independently score the original set and the exact validation pairs without generating new tokens. There is no evidence yet that any files were missing or extraneous.
3. Record sampling conditions. The archived script specifies FlashAttention 2 and batch size 8 per process with no explicit PyTorch seed. The new run uses batch size 64 on one H100 and PyTorch seed 42. Both specify top-k 100 and temperature 1.0. After establishing the checkpoint and demonstration, compare one factor at a time on a fixed sample list. Use the complete split for any reported FID. Keep sensitivity tests separate from the primary measurement.

The discrepancy remains unresolved. The new measurement cannot certify an exact reproduction of the historical 1B segmentation score.

[Full ADE20K results](results.md) · [Image evaluation commands](image_eval.md)
