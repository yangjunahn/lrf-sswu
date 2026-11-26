import argparse

from common.local import evaluate_local

from .predictor import predict_acf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="outputs/acf")
    parser.add_argument("--history", type=int, default=128)
    parser.add_argument("--order", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subsample", type=int, default=1)
    args = parser.parse_args()
    evaluate_local(args.data, predict_acf, dict(order=args.order, ridge=args.ridge), args.history, args.out,
                   split=args.split, workers=args.workers, subsample=args.subsample)


if __name__ == "__main__":
    main()
