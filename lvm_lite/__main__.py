"""LVM-Lite visual generation, fine-tuning and evaluation."""

import argparse
import json
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import torch
import transformers

from .data import SUPPORT, download_ade, extract_ade, verify_ade
from .model import load_model, load_tokenizer, model_spec, resolve_checkpoint
from .tasks import evaluate, prepare_codes, prepare_inception
from .tasks.prompts import TASKS


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    modules = {
        "replay": ("replay", "Audit saved ADE20K predictions or render them with the VQGAN"),
        "video": ("video", "Continue a video or image sequence"),
        "demo": ("demo", "Open the local video interface"),
        "finetune": ("finetune", "Train a LoRA adapter from local videos"),
        "benchmark": ("video_eval", "Prepare, run or rescore UCF-101"),
    }
    if argv and argv[0] in modules:
        module, _ = modules[argv[0]]
        return import_module("." + module, package="lvm_lite").main(
            argv[1:], prog=f"lvm-lite {argv[0]}"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, (_, help_text) in modules.items():
        commands.add_parser(name, help=help_text)
    extract = commands.add_parser("extract", help="Stage ADE validation and prompt pairs from ZIP")
    source = extract.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument(
        "--download", action="store_true", help="Fetch ADE20K from MIT or verify the cache"
    )
    extract.add_argument("--root", type=Path, required=True)
    check = commands.add_parser(
        "validate", help="Check all ADE20K validation pairs and the two supports"
    )
    check.add_argument("--root", type=Path, required=True)
    prepare = commands.add_parser(
        "prepare", help="Fetch and verify trusted snapshots using the Hub cache"
    )
    prepare.add_argument("--model", choices=["1b", "3b"], nargs="+", default=["1b", "3b"])
    prepare.add_argument(
        "--inception", type=Path, help="Also prepare the FID network at this location"
    )
    for name in ("encode", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--task", choices=TASKS, required=True)
        p.add_argument("--model", choices=["1b", "3b"], required=name == "evaluate", default="1b")
        p.add_argument(
            "--support", help="Override the demonstration with a training image filename"
        )
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument(
            "--limit", type=int, default=0, help="0 uses the full supplied validation directory"
        )
        p.add_argument(
            "--cache", type=Path, required=name == "encode", help="Directory for verified VQ grids"
        )
        p.add_argument("--offline", action="store_true")
        p.add_argument("--vq-dir", type=Path)
        if name == "evaluate":
            p.add_argument("--llm-dir", type=Path)
            p.add_argument(
                "--legacy-zero",
                action="store_true",
                help="Map nonvisual IDs to VQ code zero after sampling and report counts",
            )
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--inception", type=Path, help="Verified torch-fidelity network for FID")
            p.add_argument(
                "--isc", action="store_true", help="Also score IS on supported generation tasks"
            )
    args = parser.parse_args(argv)
    if args.action == "extract":
        report = download_ade(args.root) if args.download else extract_ade(args.archive, args.root)
        print(json.dumps(report, indent=2))
        return
    if args.action == "validate":
        print(json.dumps(verify_ade(args.root), indent=2))
        return
    if args.action == "prepare":
        entries = [model_spec(size)["llm"] for size in args.model] + [model_spec("1b")["vq"]]
        for item in entries:
            resolve_checkpoint(item)
            print("Verified", item["repo"], item["revision"])
        if args.inception:
            prepare_inception(args.inception)
        return
    spec = model_spec(args.model)
    if args.batch_size < 1 or args.limit < 0:
        parser.error("Use a positive batch size and a nonnegative limit")
    if args.action == "evaluate":
        if args.output.exists():
            parser.error("Choose a new output directory")
        if args.isc and (not args.inception or args.task.endswith("-d")):
            parser.error("--isc needs a generation task and --inception")
    env = dict(device=args.device, vq_dir=args.vq_dir, offline=args.offline)
    options = dict(
        support=args.support or SUPPORT.get(args.task),
        limit=args.limit,
        batch_size=args.batch_size,
        code_cache=args.cache,
    )
    if args.action == "encode":
        model = load_tokenizer(spec, **env)
        result = prepare_codes(model, args.task, args.root, **options)
    else:
        tick = time.monotonic()
        model = load_model(spec, llm_dir=args.llm_dir, **env)
        model.legacy_zero = args.legacy_zero
        result = evaluate(
            model,
            args.task,
            args.root,
            args.output,
            seed=args.seed,
            weights=args.inception,
            isc=args.isc,
            **options,
        )
        result.update(
            {
                "scale": args.model,
                "device": args.device,
                "hardware": torch.cuda.get_device_name()
                if args.device == "cuda"
                else platform.machine(),
                "llm_dtype": str(next(model.llm.parameters()).dtype),
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "elapsed_s": round(time.monotonic() - tick, 3),
                "checkpoints": {
                    key: {k: spec[key][k] for k in ("repo", "revision", "sha256")}
                    for key in ("llm", "vq")
                },
            }
        )
        (args.output / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps({k: v for k, v in result.items() if k != "queries"}, indent=2))


if __name__ == "__main__":
    main()
