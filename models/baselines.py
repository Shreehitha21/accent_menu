import torch
import torch.nn as nn
import torchaudio

class MFCCClassifier(nn.Module):
    def __init__(self, num_classes, n_mfcc=40):
        super().__init__()
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=16000, n_mfcc=n_mfcc
        )
        self.conv = nn.Sequential(
            nn.Conv1d(n_mfcc, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: [Batch, Time]
        x = self.mfcc_transform(x) # [Batch, n_mfcc, Time]
        x = self.conv(x)           # [Batch, 128, 1]
        x = x.squeeze(-1)
        return self.fc(x)