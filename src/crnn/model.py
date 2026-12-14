import torch
import torch.nn as nn

class ChordCRNN(nn.Module):
    # chroma -> conv -> BI LSTM -> per frame chord logits.
    # Input is (T, 12) for a single song (no batch dim), output is (T, num_classes),

    def __init__(self, n_chroma=12, n_classes=25, conv_channels=(32, 64),
                 lstm_hidden=128, lstm_layers=2, dropout=0.3):
        super().__init__()

        layers = []
        in_ch = n_chroma
        for out_ch in conv_channels:
            layers.append(nn.Conv1d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout * 0.5))
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        self.lstm = nn.LSTM(
            in_ch, lstm_hidden, lstm_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(2 * lstm_hidden, lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, n_classes),
        )

    def forward(self, x):
        # collapse a stray batch dim (1, T, 12) -> (T, 12)
        if x.dim() == 3:
            x = x.squeeze(0)

        # conv1d needs (C, T) and always wants a batch dim, so fake one
        x = x.t().unsqueeze(0) # (1, 12, T)
        x = self.conv(x).squeeze(0).t()  # (T, C)
        x, _ = self.lstm(x) # (T, 2H)
        return self.head(x) # (T, n_classes)