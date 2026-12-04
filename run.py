"""Run MixPFN-v2 inference or score archived paper predictions."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("predict", help="Infer composition from standardized NPZ packets")
    for name in ("support", "query", "scalers", "episode"):
        model.add_argument(f"--{name}", type=Path)
    for name in ("adapter", "backbone", "output"):
        model.add_argument(f"--{name}", type=Path, required=True)
    model.add_argument("--limit", type=int)
    model.add_argument("--seed", type=int, default=0)
    model.add_argument("--device", default="cuda:0")
    score = sub.add_parser("score", help="Recompute metrics from extracted paper evidence")
    score.add_argument("evidence", type=Path)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        from mixpfn.score import score_bundle
        score_bundle(args.evidence, args.output)
        return
    packets = (args.support, args.query, args.scalers)
    if args.episode is not None and any(packets):
        model.error("Use either --episode or the three individual packet files")
    if args.episode is None and not all(packets):
        model.error("Provide --episode or all of --support, --query, and --scalers")
    import numpy as np
    from mixpfn.inference import predict
    result = predict(
        args.support, args.query, args.scalers, args.adapter,
        args.backbone, args.seed, args.device, args.limit, episode=args.episode,
    )
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **result)


if __name__ == "__main__":
    main()
