from torch import nn


class PermuteToChannelsFirst(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class PermuteToTimeFirst(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups=1, bias=True):
        super().__init__()
        self.left_padding = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0, groups=groups, bias=bias)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.left_padding, 0)))


class ModernTCNBlock(nn.Module):
    def __init__(self, channels, kernel_size=31, expansion=2.0, dropout=0.1):
        super().__init__()
        hidden = int(channels * expansion)
        self.dwconv = CausalConv1d(channels, channels, kernel_size, groups=channels, bias=True)
        self.norm = ChannelLayerNorm(channels)
        self.pwffn = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.pwffn(self.norm(self.dwconv(x))) + x


class ModernTCNBackbone(nn.Module):
    def __init__(self, in_dof=6, channels=128, num_blocks=6, kernel_size=31, expansion=2.0, dropout=0.1,
                 stem_kernel_size=7):
        super().__init__()
        self.input_proj = nn.Sequential(PermuteToChannelsFirst(),
                                        CausalConv1d(in_dof, channels, stem_kernel_size, bias=True))
        self.blocks = nn.ModuleList([ModernTCNBlock(channels, kernel_size, expansion, dropout)
                                     for _ in range(num_blocks)])
        self.out_permute = PermuteToTimeFirst()

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.out_permute(x)


class CausalModernTCN(nn.Module):
    def __init__(self, in_dof=6, out_dof=6, in_len=128, out_len=64, channels=128, num_blocks=6, kernel_size=31,
                 expansion=2.0, dropout=0.1, stem_kernel_size=7, head_dropout=0.1):
        super().__init__()
        self.in_len, self.out_len, self.out_dof = in_len, out_len, out_dof
        self.backbone = ModernTCNBackbone(in_dof, channels, num_blocks, kernel_size, expansion, dropout,
                                          stem_kernel_size)
        self.temporal_projection = nn.Sequential(nn.Linear(in_len, out_len), nn.GELU(), nn.Dropout(head_dropout))
        self.output_projection = nn.Linear(channels, out_dof)

    def forward(self, x):
        x = self.backbone(x).transpose(1, 2)
        x = self.temporal_projection(x).transpose(1, 2)
        return self.output_projection(x)


CONFIG = dict(in_dof=6, out_dof=6, in_len=128, out_len=64, channels=128, num_blocks=6, kernel_size=31,
              expansion=2.0, dropout=0.1, stem_kernel_size=7, head_dropout=0.1)
