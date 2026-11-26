from common.train import build_parser, train_and_test

from .model import CONFIG, CausalModernTCN


def main():
    args = build_parser("outputs/moderntcn", learning_rate=1e-3).parse_args()
    train_and_test(CausalModernTCN, CONFIG, args)


if __name__ == "__main__":
    main()
