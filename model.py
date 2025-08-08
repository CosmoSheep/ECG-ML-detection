import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, use_dropout=True):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=15, padding=7)

        self.bn2 = nn.BatchNorm1d(channels)
        self.relu2 = nn.ReLU()
        self.dropout = nn.Dropout(0.2) if use_dropout else nn.Identity()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=15, padding=7)

        self.pool = nn.MaxPool1d(kernel_size=2)

    def forward(self, x):
        residual = self.pool(x)  # downsample shortcut

        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout(out)
        out = self.conv2(out)

        out = self.pool(out)  # match pooling to residual
        return out + residual

class ECGResNet(nn.Module):
    def __init__(self, num_classes=1):  # Binary classification (1 output)
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        self.conv_block = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=15, padding=7),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=15, padding=7)
        )
        self.block1_pool = nn.MaxPool1d(kernel_size=2)

        self.res_blocks = nn.Sequential(*[
            ResidualBlock(128, use_dropout=True) for _ in range(2)
        ])

        self.final = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # global average pool
            nn.Flatten(),
            nn.Linear(128, 1),  # Output a single value
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.conv_block(x)
        x = self.block1_pool(x)
        x = self.res_blocks(x)
        x = self.final(x)
        return torch.sigmoid(x)  # Sigmoid activation for binary classification

class ECGTransformer(nn.Module):
    def __init__(self, input_dim=200, model_dim=128, num_heads=4, num_layers=2, num_classes=4, seq_len=20):
        super().__init__()
        self.input_proj = nn.Conv1d(input_dim, model_dim, kernel_size=3, padding=1)
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads, batch_first=True),
            num_layers=num_layers
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, model_dim))
        self.classifier = nn.Linear(model_dim, num_classes)

    def forward(self, x):  # x: (B, seq_len, input_dim)
        x = x.transpose(1, 2)              # (B, input_dim, seq_len)
        x = self.input_proj(x)             # (B, model_dim, seq_len)
        x = x.transpose(1, 2)              # (B, seq_len, model_dim)
        x = x + self.pos_embedding         # add positional encoding
        x = self.transformer_encoder(x)    # (B, seq_len, model_dim)
        out = self.classifier(x)           # (B, seq_len, num_classes)
        return out
