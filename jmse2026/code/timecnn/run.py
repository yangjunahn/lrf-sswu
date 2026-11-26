from common.train import build_parser, train_and_test

from .model import CONFIG, TimeCNNRegressor


def main():
    args = build_parser("outputs/timecnn", learning_rate=1e-3).parse_args()
    train_and_test(TimeCNNRegressor, CONFIG, args)


if __name__ == "__main__":
    main()
