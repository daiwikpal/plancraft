import argparse
import json
from .runner import run


def main():
    parser = argparse.ArgumentParser(description="Generate Plancraft expert data or evaluate simulator controls")
    parser.add_argument("command", choices=["generate", "evaluate"])
    parser.add_argument("--split", choices=["train", "val", "test", "test.small"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline", choices=["expert", "always-impossible"], default="expert")
    parser.add_argument("--agent", help="Import path module:Class; implements reset(seed=...) and act(observation)")
    parser.add_argument("--condition", choices=list("ABC"), default="A")
    args = parser.parse_args()
    if args.command == "generate" and (args.baseline != "expert" or args.agent):
        parser.error("Training data must use the expert")
    print(json.dumps(run(args.split, args.out, args.limit, args.max_steps, args.seed, args.baseline, args.command == "generate", args.agent, args.condition), indent=2))


if __name__ == "__main__":
    main()
