"""Command line entry point. With no arguments, run only the tiny offline check."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from federated.protocol import Registry, profiles_for
from utils.config import ROOT, load_config
from utils.resources import build_schedule


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RAISE synchronous FedMoE simulator")
    parser.add_argument("--config", default=ROOT / "configs" / "smoke.yaml", type=Path)
    parser.add_argument("--set", dest="overrides", default=[], nargs="+", action="extend",
                        metavar="KEY=VALUE", help="Override a flat config setting, e.g. alpha=0.5")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--download", action="store_true", help="Allow torchvision dataset downloads")
    parser.add_argument("--resume", type=Path, help="Trusted local latest.pt from an earlier run")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate --resume without training or writing a new run")
    parser.add_argument("--output", type=Path, help="New directory for logs and model states")
    parser.add_argument("--check", action="store_true",
                        help="Validate configuration and first-round budgets without training")
    args = parser.parse_args(argv)
    if args.evaluate_only and (not args.resume or args.check or args.output):
        parser.error("--evaluate-only requires --resume and cannot use --check or --output")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.device:
        args.overrides.append(f"device={args.device}")
    if args.download:
        args.overrides.append("download=true")
    cfg = load_config(args.config, args.overrides)
    if args.check:
        from data import dataset_spec
        widths = {"resnet18": 512, "resnet50": 2048, "mobilenet_v2": 1280, "tiny": 12}
        registry = Registry(cfg, widths[cfg.backbone] * dataset_spec(cfg.dataset)[2])
        plans = build_schedule(cfg)
        for plan in plans:
            if plan.profiles_after is not None:
                profiles_for(plan.profiles_after, cfg.experts, registry.head_size)
        snapshot, scores, budgets = registry.prepare(plans[0].resources)
        print(json.dumps({"dataset": cfg.dataset, "rounds": len(plans),
                          "initial_eligible": snapshot.eligible,
                          "initial_scores": scores, "initial_budgets": budgets}, indent=2))
        return
    from federated.trainer import Trainer

    if args.evaluate_only:
        runner = Trainer(cfg, args.resume, evaluation_only=True)
        print(json.dumps({"round": len(runner.history), **runner.evaluate()}, indent=2))
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or Path("runs") / f"{cfg.dataset}-{stamp}"
    if output.exists():
        raise FileExistsError(f"Use a new run directory: {output}")
    print(f"Config: {args.config}. Provisional defaults: configs/reference.yaml", flush=True)
    print(f"Output: {output.resolve()}", flush=True)
    summary = Trainer(cfg, args.resume).run(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
