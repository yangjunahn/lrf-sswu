from common.train import build_parser, train_and_test

from .model import CONFIG, PatchTransformerRegressor


def main():
    args = build_parser("outputs/transformer", learning_rate=5e-4).parse_args()
    train_and_test(PatchTransformerRegressor, CONFIG, args)


if __name__ == "__main__":
    main()
