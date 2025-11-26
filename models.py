# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_EFFECTS = 7
MAX_CHAIN = 4
PAD_CLASS = NUM_EFFECTS
CHAIN_SLOT_CLASSES = NUM_EFFECTS + 1
PARAM_DIM = 13

class MultiHeadOutput(nn.Module):
    def __init__(self, in_dim, hidden=512, dropout=0.2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.presence = nn.Linear(hidden, NUM_EFFECTS)
        self.chain_slots = nn.ModuleList([nn.Linear(hidden, CHAIN_SLOT_CLASSES) for _ in range(MAX_CHAIN)])
        self.params = nn.Linear(hidden, PARAM_DIM)

    def forward(self, x):
        x = self.fc(x)
        pres = self.presence(x)
        chain_logits = torch.stack([slot(x) for slot in self.chain_slots], dim=1)
        params = self.params(x)
        return pres, chain_logits, params

# ------------------ CNN2D ------------------
class CNN2D(nn.Module):
    def __init__(self, in_channels=1, base=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1), nn.BatchNorm2d(base), nn.GELU(),
            nn.Conv2d(base, base, 3, padding=1), nn.BatchNorm2d(base), nn.GELU(),
            nn.MaxPool2d((2,2)),

            nn.Conv2d(base, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.GELU(),
            nn.Conv2d(base*2, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.GELU(),
            nn.MaxPool2d((2,2)),

            nn.Conv2d(base*2, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.GELU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.head = MultiHeadOutput(base*4)

    def forward(self, x):
        h = self.conv(x)  # [B, C, 1, 1]
        h = h.view(h.size(0), -1)
        return self.head(h)

# ------------------ CRNN (fixed) ------------------
class CRNN(nn.Module):
    def __init__(self, in_channels=1, cnn_ch=32, rnn_hidden=512):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, cnn_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(cnn_ch, cnn_ch*2, 3, padding=1), nn.GELU(),
            nn.MaxPool2d((2,2)),           # halves F and T
            nn.Conv2d(cnn_ch*2, cnn_ch*4, 3, padding=1), nn.GELU(),
            nn.MaxPool2d((2,2)),           # halves F and T again
            nn.AdaptiveAvgPool2d((1, None))# <--- CRITICAL: collapse freq to 1
        )

        # after conv: shape = [B, C2, 1, T']
        # LSTM input size = C2 (NOT F*C)
        self.rnn = nn.LSTM(
            input_size=cnn_ch*4,          # 128 normally
            hidden_size=rnn_hidden//2,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.head = MultiHeadOutput(rnn_hidden)

    def forward(self, x):
        # x: [B,1,F,T]
        h = self.conv(x)                 # [B, C2, 1, T']
        h = h.squeeze(2)                 # [B, C2, T']
        h = h.permute(0,2,1)             # [B, T', C2]
        out, _ = self.rnn(h)             # [B, T', hidden]
        feat = out.mean(dim=1)           # global mean pooling
        return self.head(feat)

# ------------------ TCNN (1D temporal, freq_bins param) ------------------
class TCNN(nn.Module):
    def __init__(self, in_channels=1, freq_bins=128, ch=128):
        super().__init__()
        # will treat freq as channels for 1D conv over time
        self.freq_bins = freq_bins
        self.conv1 = nn.Conv1d(in_channels=freq_bins, out_channels=ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(ch, ch*2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(ch*2, ch*4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = MultiHeadOutput(ch*4)

    def forward(self, x):
        # x: [B,1,F,T] -> [B,F,T] -> conv1d expects [B, C_in=F, L=T]
        x = x.squeeze(1)
        # safety: if freq dimension doesn't match conv in_channels, adapt via linear projection
        if x.shape[1] != self.conv1.in_channels:
            # project freq dim -> expected channels
            proj = nn.Conv1d(x.shape[1], self.conv1.in_channels, kernel_size=1).to(x.device)
            x = proj(x)
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = F.gelu(self.conv3(h))
        h = self.pool(h).squeeze(-1)
        return self.head(h)

# ------------------ Residual Block ------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out =        self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


# ------------------ ResNet for Spectrograms ------------------
class ResNetAudio(nn.Module):
    def __init__(self, block=BasicBlock, layers=[2,2,2,2], base_ch=32):
        super().__init__()

        self.in_ch = base_ch

        # Initial conv
        self.conv1 = nn.Conv2d(1, base_ch, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1   = nn.BatchNorm2d(base_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(block, base_ch,   layers[0], stride=1)
        self.layer2 = self._make_layer(block, base_ch*2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, base_ch*4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, base_ch*8, layers[3], stride=2)

        # Adaptive pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))

        # Multi-head output
        final_dim = base_ch * 8 * block.expansion
        self.head = MultiHeadOutput(final_dim)

    def _make_layer(self, block, out_ch, blocks, stride):
        layers = [block(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        for _ in range(1, blocks):
            layers.append(block(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [B,1,F,T]
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)        # [B,C,1,1]
        out = torch.flatten(out, 1)    # [B,C]

        return self.head(out)
