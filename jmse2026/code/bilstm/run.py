from common.train import build_parser, train_and_test

from .model import CONFIG, BiLSTMRegressor


def main():
    args = build_parser("outputs/bilstm", learning_rate=1e-3).parse_args()
    train_and_test(BiLSTMRegressor, CONFIG, args)


if __name__ == "__main__":
    main()
