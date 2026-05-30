import torch
import torch.nn as nn

class Chomp1d(nn.Module):
    def __init__(self, chomp: int):
        super().__init__(); self.chomp = chomp
    def forward(self, x):
        return x[..., :-self.chomp] if self.chomp > 0 else x

class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k=5, d=1, pdrop=0.1):
        super().__init__()
        pad = (k - 1) * d
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=d),
            Chomp1d(pad),
            nn.ReLU(inplace=True),
            nn.Dropout(pdrop),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=d),
            Chomp1d(pad),
            nn.ReLU(inplace=True),
            nn.Dropout(pdrop),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
    def forward(self, x):
        out = self.net(x)
        return out + self.down(x)

class TinyTCN(nn.Module):
    def __init__(self, in_ch=6, hid=64, levels=5, k=5, pdrop=0.1, out_ch=3):
        super().__init__()
        blocks, c_in = [], in_ch
        for i in range(levels):
            d = 2 ** i
            blocks.append(TCNBlock(c_in, hid, k=k, d=d, pdrop=pdrop))
            c_in = hid
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Conv1d(hid, hid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hid, out_ch, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self, x):  # [B,C,T]
        h = self.tcn(x)
        logits = self.head(h)  # [B,3,T]
        return logits