from torch import nn


class TimeCNNRegressor(nn.Module):
    def __init__(self, in_dof=6, out_dof=6, in_len=128, out_len=64, cnn_channels=64, kernel_sizes=(51, 41, 31, 9),
                 conv_use_bn=True, conv_dropout=0.1, head_hidden_dim=256):
        super().__init__()
        self.out_dof, self.out_len = int(out_dof), int(out_len)
        layers = []
        channels = in_dof
        for kernel in kernel_sizes:
            layers.append(nn.Sequential(
                nn.Conv1d(channels, cnn_channels, kernel_size=kernel, stride=1, padding=kernel // 2),
                nn.BatchNorm1d(cnn_channels) if conv_use_bn else nn.Identity(),
                nn.ReLU(),
            ))
            channels = cnn_channels
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(conv_dropout) if conv_dropout > 0 else nn.Identity()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(cnn_channels, head_hidden_dim), nn.ReLU(),
                                nn.Linear(head_hidden_dim, out_len * out_dof))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for block in self.layers:
            x = block(x)
        x = self.dropout(x)
        x = self.global_pool(x)
        return self.fc(x).view(-1, self.out_len, self.out_dof)


CONFIG = dict(in_dof=6, out_dof=6, in_len=128, out_len=64, cnn_channels=64, kernel_sizes=[51, 41, 31, 9],
              conv_use_bn=True, conv_dropout=0.1, head_hidden_dim=256)
