import argparse

from common.local import evaluate_local

from .predictor import predict_dmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="outputs/dmd")
    parser.add_argument("--history", type=int, default=128)
    parser.add_argument("--delay", type=int, default=32)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--no-stabilize", action="store_true")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subsample", type=int, default=1)
    args = parser.parse_args()
    evaluate_local(args.data, predict_dmd, dict(delay=args.delay, rank=args.rank, stabilize=not args.no_stabilize),
                   args.history, args.out, split=args.split, workers=args.workers, subsample=args.subsample)


if __name__ == "__main__":
    main()
