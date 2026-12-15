import torch
from torch import nn
import numpy as np
from tqdm import tqdm
from model import ChordCRNN
from dataset import ChordDataset

SAMPLE_RATE = 22050
BATCH_SIZE = 8
START_EPOCH = 0
EPOCHS = 30
LEARNING_RATE = 1e-3
DEVICE = "cuda"
BEST_PATH = "src/crnn/best_model.pt"

# training = ChordDataset("data/processed/train_original.csv", "data/audio", "data/chroma")
training = ChordDataset("data/processed/train_audio_augmented.csv", "data/audio", "data/chroma")
validation = ChordDataset("data/processed/validation.csv", "data/audio", "data/chroma")

model = ChordCRNN(
    n_chroma=12,
    n_classes=25,
).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

# -- UNCOMMENT TO RESUME CHECKPOINT --
# checkpoint = torch.load(BEST_PATH, weights_only=True)
# model.load_state_dict(checkpoint["model_state_dict"])
# optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
# START_EPOCH = checkpoint["epoch"] + 1

best_val_loss = float("inf")
model.train()
for e in range(START_EPOCH, EPOCHS):
    total_loss = 0
    with tqdm(total=len(training), desc=f"EPOCH {e + 1}") as progress:
        model.train()
        for i, (chroma, one_hot) in enumerate(training):
            x = torch.from_numpy(chroma).float().to(DEVICE)
            y = torch.from_numpy(one_hot).float().to(DEVICE)

            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix({
                "ave_loss": total_loss / (i + 1)
            })
            progress.update(1)

        total_val_loss = 0
        total_val_acc = 0
        model.eval()
        for i, (chroma, one_hot) in enumerate(validation):
            x = torch.from_numpy(chroma).float().to(DEVICE)
            y = torch.from_numpy(one_hot).float().to(DEVICE)
            logits: torch.Tensor = model(x)
            loss = loss_fn(logits, y)
            total_val_loss += loss.item()
            
            answer = (logits == logits.max())
            total_val_acc += torch.sum(logits.argmax(dim=1) == y.argmax(dim=1)).item() / y.shape[0]
        progress.set_postfix({
            "ave_loss": total_loss / len(training),
            "val_acc": total_val_acc / len(validation) * 100,
            "val_loss": total_val_loss / len(validation)
        })

        if(total_val_loss / len(validation) < best_val_loss):
            best_val_loss = total_val_loss / len(validation)
            torch.save({
                "epoch": e,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, BEST_PATH)
            progress.set_description(f"EPOCH {e + 1} (best)")