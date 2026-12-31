# Validation metadata for Kinetics-600 and Something-Something V2

[Table 10 in the LVM-Lite preprint](https://openreview.net/pdf/efdde62bbd39ef435017a63b44b21f199d392151.pdf#page=19) lists 31,593 Kinetics-600 and 24,777 Something-Something V2 validation samples. These checks audit the provider files. They do not download videos, choose frames or compute FVD.

## Run the audit

Obtain [val.txt](https://s3.amazonaws.com/kinetics/600/annotations/val.txt) and optionally [val.csv](https://s3.amazonaws.com/kinetics/600/annotations/val.csv) from the [CVD Foundation](https://github.com/cvdfoundation/kinetics-dataset#kinetics-600). Download the labels ZIP from [Qualcomm](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) under the [dataset terms](https://www.qualcomm.com/developer/software/something-something-v-2-dataset). Each dataset can be checked independently.

```sh
python -m lvm_lite.video_splits --kinetics-txt val.txt --kinetics-csv val.csv \
  --ssv2-zip 20bn-something-something-download-package-labels.zip \
  --output outputs/validation-metadata
```

The command verifies pinned SHA-256 digests and writes ordered basenames to `k600-val.txt` and `ssv2-val.txt` together with checksums and counts in `metadata.json`. Use a new output directory. A different checksum requires inspecting the source version before comparing results.

## Findings

**Kinetics-600.** The TXT lists 29,791 distinct MP4 filenames from 29,782 YouTube IDs. Its 31,593 physical lines also contain one root heading, 600 class names, 600 section headings and 601 blank or whitespace-only lines. The line count matches the number in Table 10. The origin of that number and the historical evaluation set remain unverified. Obtain the original clip manifest before claiming a match. The provider marks the CSV incomplete. It has 28,318 distinct timestamped clips, of which 13,691 also appear in the TXT. The tool keeps the two sources separate.

**Something-Something V2.** The ZIP contains 24,777 distinct validation IDs spanning 174 templates. None occurs in the train or test lists. This agrees with the [provider's published count](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) and Table 10. File availability and decoding still need verification on an authorized copy of the videos.
