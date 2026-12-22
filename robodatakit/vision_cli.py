"""Lightweight CLI registration. Nonvisual commands never import PyTorch, MuJoCo or video libraries."""

import json
from pathlib import Path

COMMANDS = ("grasp-demo", "vision-prepare", "vision-train", "vision-eval")


def register(commands):
    demo = commands.add_parser(
        "grasp-demo", help="Render two synchronized MuJoCo cameras and scripted demonstrations"
    )
    demo.add_argument("--train", type=int, default=96)
    demo.add_argument("--validation", type=int, default=16)
    demo.add_argument("--seed", type=int, default=1000)
    prepare = commands.add_parser(
        "vision-prepare", help="Create causal RGB windows from a v0.8 physical export"
    )
    prepare.add_argument("--camera", action="append", help="Repeat in desired camera order")
    prepare.add_argument("--max-age-ms", type=float)
    for cmd in [demo, prepare]:
        cmd.add_argument("--size", type=int, default=64)
    train = commands.add_parser("vision-train", help="Train one or more vision policies from a plan")
    train.add_argument("--plan", type=Path, required=True)
    train.add_argument("--resnet18", type=Path, help="Local torchvision ResNet-18 weights")
    train.add_argument("--vit-b-16", type=Path, help="Local torchvision ViT-B/16 weights")
    ev = commands.add_parser("vision-eval", help="Re-evaluate a trusted .pt file on the matching corpus")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--trials", type=int)
    ev.add_argument("--trial-seed", type=int)
    for cmd in [prepare, train, ev]:
        cmd.add_argument("dataset", type=Path)
    for cmd in [demo, prepare, train, ev]:
        cmd.add_argument("--output", type=Path, required=True, help="Choose a new output directory")


def dispatch(args):
    from .vision_corpus import grasp_demo, prepare_visual

    cmd = args.command
    if cmd == "grasp-demo":
        manifest = grasp_demo(
            args.output, train=args.train, validation=args.validation, size=args.size, seed=args.seed
        )
    elif cmd == "vision-prepare":
        manifest = prepare_visual(
            args.dataset, args.output, cameras=args.camera, size=args.size, max_age_ms=args.max_age_ms
        )
    else:
        from .visual import run_visual, evaluate_visual

        if cmd == "vision-train":
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            result = run_visual(
                args.dataset,
                args.output,
                plan,
                weights=dict(resnet18=args.resnet18, vit_b_16=args.vit_b_16),
            )
        else:
            result = evaluate_visual(
                args.dataset,
                args.output,
                args.checkpoint,
                trials=args.trials,
                trial_seed=args.trial_seed,
            )
        for r in result["runs"]:
            rates = " ".join(
                f"{k}={v['successes']}/{v['trials']}" for k, v in (r["rollout"] or {}).items()
            )
            print(f"{r['name']} MAE={r['metrics']['mae']:.6f} {rates}")
        print(args.output / "report.html")
        return 0
    print(f"train={manifest['train_frames']} validation={manifest['validation_frames']} frames")
    print(args.output / "manifest.json")
    return 0
