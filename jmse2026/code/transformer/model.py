import torch
from torch import nn


class PatchTransformerRegressor(nn.Module):
    def __init__(self, in_dof=6, out_dof=6, in_len=128, out_len=64, patch_len=16, patch_stride=8, d_model=128,
                 nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1, channel_mode="mixed", head_dropout=0.0):
        super().__init__()
        assert channel_mode in ("independent", "mixed")
        assert in_dof == out_dof
        self.in_dof, self.out_dof, self.in_len, self.out_len = int(in_dof), int(out_dof), int(in_len), int(out_len)
        self.patch_len, self.patch_stride, self.channel_mode = int(patch_len), int(patch_stride), channel_mode
        self.num_patches = (self.in_len - self.patch_len) // self.patch_stride + 1
        patch_dim = self.patch_len * (1 if channel_mode == "independent" else self.in_dof)
        self.embed = nn.Linear(patch_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        head_out = self.out_len if channel_mode == "independent" else self.out_len * self.out_dof
        self.head = nn.Sequential(nn.Flatten(start_dim=-2), nn.Dropout(head_dropout),
                                  nn.Linear(self.num_patches * d_model, head_out))

    def _patches(self, x):
        patches = x.unfold(1, self.patch_len, self.patch_stride)
        return patches.flatten(2) if x.dim() == 3 else patches

    def forward(self, x):
        batch = x.size(0)
        if self.channel_mode == "independent":
            z = self._patches(x.permute(0, 2, 1).reshape(batch * self.in_dof, self.in_len))
        else:
            z = self._patches(x)
        z = self.drop(self.embed(z) + self.pos)
        z = self.norm(self.encoder(z))
        y = self.head(z)
        if self.channel_mode == "independent":
            return y.view(batch, self.in_dof, self.out_len).permute(0, 2, 1)
        return y.view(batch, self.out_len, self.out_dof)


CONFIG = dict(in_dof=6, out_dof=6, in_len=128, out_len=64, patch_len=16, patch_stride=8, d_model=128, nhead=8,
              num_layers=3, dim_feedforward=256, dropout=0.1, channel_mode="mixed", head_dropout=0.0)
