#!/usr/bin/env bash
# Run from a checkout. Relative paths are interpreted in the calling directory.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
env_dir=${LVM_VENV:-"$root/.lvm-venv"}
python_bin=${PYTHON:-python3}
if [ "$#" -eq 0 ]; then set -- demo --open; fi

# Shortcuts keep the measured settings in one place. The full CLI is still available.
usage() {
    printf '%s\n' 'bash run.sh login' \
        'bash run.sh ucf101 {1b|3b}' \
        'bash run.sh ade20k {1b|3b} [path/to/ADEChallengeData2016]'
}
fail_usage() { usage >&2; exit 2; }
case "$1" in
    login) [[ $# == 1 ]] || fail_usage ;;
    ucf101|ade20k)
        if [[ ${2:-} == --help ]]; then usage; exit 0; fi
        [[ ${2:-} == 1b || ${2:-} == 3b ]] || fail_usage
        if [[ ! ${LVM_BATCH_SIZE:-1} =~ ^[1-9][0-9]*$ ]]; then
            echo "LVM_BATCH_SIZE must be a positive integer." >&2
            exit 2
        fi
        if [[ $1 == ucf101 ]]; then
            [[ $# == 2 ]] || fail_usage
            batch=64
            if [[ $2 == 3b ]]; then batch=32; fi
            set -- benchmark --download --device cuda --model "$2" \
                --batch-size "${LVM_BATCH_SIZE:-$batch}"
        else
            [[ $# == 2 || $# == 3 ]] || fail_usage
            if [[ $# == 3 && ! -d $3 ]]; then
                echo "Expected an extracted ADEChallengeData2016 directory at $3" >&2
                exit 2
            fi
            for path in "outputs/$2-ade20k-d" "outputs/$2-ade20k-g"; do
                if [[ -e $path ]]; then
                    echo "$path already exists. Move existing results before rerunning." >&2
                    exit 2
                fi
            done
        fi
        ;;
    -h|--help) usage ;;
esac
case "$1" in
    demo) extras="demo" ;;
    video|finetune|benchmark) extras="video" ;;
    ade20k|evaluate|replay) extras="metrics" ;;
    *) extras="" ;;
esac

if [[ ! -x "$env_dir/bin/python" ]]; then
    "$python_bin" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else "Use Python 3.11 to 3.13")'
    if "$python_bin" -c 'import torch;assert torch.__version__.split("+")[0]=="2.8.0"' 2>/dev/null; then
        "$python_bin" -m venv --system-site-packages "$env_dir"
    else
        "$python_bin" -m venv "$env_dir"
    fi
fi
py="$env_dir/bin/python"
signature=$("$py" -c 'import hashlib, sys
from pathlib import Path
path = Path(sys.argv[1])
print(hashlib.sha256(path.read_bytes() + sys.version.encode()).hexdigest())' "$root/pyproject.toml")
ready="$env_dir/.lvm-$signature"
if [[ ! -f "$ready-${extras:-base}" ]]; then
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    if [[ "$(uname -s)" == Linux ]] && ! command -v nvidia-smi >/dev/null && ! "$py" -c 'import torch' 2>/dev/null; then
        "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
    fi
    "$py" -m pip install -e "$root${extras:+[$extras]}"
    # The demo includes every video dependency. Reuse it for offline video runs.
    touch "$ready-base"
    if [[ -n "$extras" ]]; then touch "$ready-$extras"; fi
    if [[ "$extras" == "demo" ]]; then touch "$ready-video"; fi
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
export HF_HUB_DISABLE_TELEMETRY=1
if [[ $1 == login ]]; then
    exec "$py" -m huggingface_hub.cli.hf auth login
elif [[ $1 == ade20k ]]; then
    lvm() { "$py" -m lvm_lite "$@"; }
    ade_root=${3:-data/ADEChallengeData2016}
    lvm prepare --model "$2" --inception weights/inception.pth
    if [[ $# == 3 ]]; then
        lvm validate --root "$ade_root"
    else
        lvm extract --download --root "$ade_root"
    fi
    for task in ade20k-d ade20k-g; do
        lvm evaluate --model "$2" --task "$task" --root "$ade_root" --device cuda \
            --offline --legacy-zero --seed 42 --batch-size "${LVM_BATCH_SIZE:-64}" \
            --inception weights/inception.pth --cache outputs/tokens --output "outputs/$2-$task"
    done
    exit 0
fi
exec "$py" -m lvm_lite "$@"
