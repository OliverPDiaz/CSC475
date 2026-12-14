import torch
import torch.nn as nn


class ChordCRNN(nn.Module):
    """
    Input:  chroma of one song, shape (T, 12) — no batch dimension.
    Output: per-frame logits, shape (T, n_classes) — no softmax applied.

    Convolutions -> local harmonic templates.
    BiLSTM       -> temporal context (past + future).
    Linear head  -> chord logits per frame.
    """

    def __init__(
        self,
        n_chroma: int = 12,
        n_classes: int = 25,
        conv_channels: tuple[int, ...] = (32, 64),
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ---- Conv stack: (C, T) -> (C', T) ----
        convs: list[nn.Module] = []
        in_ch = n_chroma
        for out_ch in conv_channels:
            convs += [
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5),
            ]
            in_ch = out_ch
        self.conv = nn.Sequential(*convs)

        # ---- Recurrent stack: (T, C) -> (T, 2H) ----
        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # ---- Classification head: (T, 2H) -> (T, n_classes) ----
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, 12) single song, no batch dim.
        if x.dim() == 3:            # tolerate a stray (1, T, 12)
            x = x.squeeze(0)

        # Conv1d wants (C, T); add the singleton batch dim the layers expect.
        x = x.transpose(0, 1).unsqueeze(0)      # (1, 12, T)
        x = self.conv(x)                        # (1, C, T)
        x = x.squeeze(0).transpose(0, 1)        # (T, C)

        x, _ = self.lstm(x)                     # (T, 2H)
        logits = self.head(x)                   # (T, n_classes)
        return logits