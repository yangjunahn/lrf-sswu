import torch
from torch import nn


class BiLSTMRegressor(nn.Module):
    def __init__(self, input_dim=6, output_dim=6, in_len=128, out_len=64, hidden_dim=256, n_layers=4,
                 bidirectional=True):
        super().__init__()
        self.in_len, self.out_len, self.output_dim = int(in_len), int(out_len), int(output_dim)
        self.bidirectional = bool(bidirectional)
        self.rnn = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True,
                           bidirectional=bidirectional)
        self.head = nn.Linear(hidden_dim * (2 if bidirectional else 1), out_len * output_dim)

    def forward(self, x):
        _, (h_n, _) = self.rnn(x)
        last = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.bidirectional else h_n[-1]
        return self.head(last).view(-1, self.out_len, self.output_dim)


CONFIG = dict(input_dim=6, output_dim=6, in_len=128, out_len=64, hidden_dim=256, n_layers=4, bidirectional=True)
