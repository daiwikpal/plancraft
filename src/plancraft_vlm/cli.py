"""Thin headless entry point (used by sbatch). All logic lives in the modules the notebook calls."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Plancraft data generation, freezing, SFT and evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=["train", "val", "test", "test.small"])
        p.add_argument("--out")
        p.add_argument("--limit", type=int)
        p.add_argument("--max-steps", type=int, default=30)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--baseline", choices=["expert", "always-impossible"], default="expert")
        p.add_argument("--agent", help="Import path module:Class; implements reset(seed=...) and act(observation)")
        p.add_argument("--condition", choices=list("ABC"), default="A")
        if name == "evaluate":
            p.add_argument("--config", help="Run config: evaluates the Qwen agent over the config's seeds")
            p.add_argument("--seeds", type=int, nargs="+")
            p.add_argument("--tag", help="Suffix for the eval directory, e.g. a checkpoint name")
            p.add_argument("--adapter", help="Override the config adapter (checkpoint selection)")
            p.add_argument("--smoke", action="store_true")
            p.add_argument("--select-checkpoint", action="store_true",
                           help="Pick the best saved checkpoint on a fixed val subset, then evaluate it")
    p = sub.add_parser("freeze")
    p.add_argument("--root", default="data/v1")
    p = sub.add_parser("verify")
    p.add_argument("--root", default="data/v1")
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p = sub.add_parser("grpo", help="Single-GPU simulator-reward GRPO from an SFT adapter")
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p = sub.add_parser("grpo-report", help="Summarize candidate rewards, ties, parsing and truncation")
    p.add_argument("--run", required=True)
    args = parser.parse_args()

    if args.command == "freeze":
        from .freeze import freeze
        result = freeze(args.root)
    elif args.command == "verify":
        from .freeze import verify_frozen
        result = {"verified": verify_frozen(args.root)}
    elif args.command == "grpo-report":
        from .grpo_report import summarize_grpo
        result = summarize_grpo(args.run)
    elif args.command == "grpo":
        from .config import load_config
        from .grpo import train_grpo
        result = train_grpo(load_config(args.config, {"smoke": args.smoke}), resume=not args.no_resume)
    elif args.command == "train":
        from .config import load_config
        from .train import train_sft
        result = train_sft(load_config(args.config, {"smoke": args.smoke}), resume=not args.no_resume)
    elif args.command == "evaluate" and args.config:
        from .config import load_config
        from .evaluate import evaluate_config, select_checkpoint
        cfg = load_config(args.config, {"smoke": args.smoke})
        adapter = select_checkpoint(cfg) if args.select_checkpoint else args.adapter
        result = evaluate_config(cfg, split=args.split, seeds=args.seeds, limit=args.limit, adapter=adapter, tag=args.tag)
    else:
        if not (args.split and args.out):
            parser.error("--split and --out are required")
        if args.command == "generate" and (args.baseline != "expert" or args.agent):
            parser.error("Training data must use the expert")
        from .runner import run
        result = run(args.split, args.out, args.limit, args.max_steps, args.seed, args.baseline,
                     args.command == "generate", args.agent, args.condition)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
