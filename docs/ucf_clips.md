# UCF-101 clip selection

The [paper, section 2.4 and Appendix A.2](https://openreview.net/pdf/efdde62bbd39ef435017a63b44b21f199d392151.pdf#page=4) uses one 16-frame clip per video. Five frames condition the model and eleven are predictions. Prepare the [official split 1 test list](ucf101.md) and obtain the videos from [UCF](https://www.crcv.ucf.edu/research/data-sets/ucf101/). Then run the CPU sampler.

```sh
python -m pip install decord==0.6.0
python -m lvm_lite.ucf_clips --root /path/to/UCF-101 \
  --list outputs/ucf101-test01.txt --seed 42 --output outputs/ucf101-clips-42.json
```

The command verifies the split digest and checks every index against the length reported by Decord. Add `--decode` to fetch each selected batch and check its shape. Some AVI files report more frames than a sequential FFmpeg decode yields. Preserve the decoder version, manifest and list order when comparing runs. Each JSON record specifies the relative path, Decord length and 16 zero-based indices, with the first five used for conditioning. Downstream preprocessing resizes RGB frames to 256 × 256 using OpenCV bilinear interpolation. The historical evaluator decoded all 16 visual grids, including the 5 prompt grids, and stored the reference and generated frames as JPEGs at quality 95.

## Sampling rule

- For more than 64 frames, draw an exclusive end index uniformly from 64 through `length - 1`. Generate 16 equally spaced points from `end - 64` through `end`, cap the final value at `end - 1`, then truncate to integers. The resulting gaps vary slightly.
- For 64 or fewer frames, generate `floor(length / 4)` equally spaced points from zero through `length`. Pad the sequence with `length` to 16 entries. Clamp to the last valid index and truncate to integers. Repetition is intentional.

The historical loader used four workers and did not record the random state for each clip. This reconstruction uses one NumPy RandomState in official order and fixes the seed before sampling. The selected indices support repeatable comparisons between model sizes. Their exact equivalence to the historical draws is unknown. The separate 256-clip comparison and FVD or Inception Score computation are outside this command.

## Split verification

For the official UCF-101 archive with SHA-256 `ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55`, the ordered seed-42 manifest produced by the command above had SHA-256 `d9faf3fb911edbc1fa531c8791e8eae38b3ff8760f169ec29e7f0ee3b6366e46`. A full Decord 0.6.0 pass with `--decode` produced the same manifest and read all 60,528 selected frames across 3,783 test videos. All paths were retained, including files with byte-identical content.

A separate sequential PyAV 16.0.1 decode counted 697,216 frames. In 71 videos Decord reported a different total, with a maximum difference of 12 frames. This is a source of variation when changing video readers.
