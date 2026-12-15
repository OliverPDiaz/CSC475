import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from dataset import LABELS, get_chroma
from model import ChordCRNN

SR = 22050
HOP = 512
CKPT = Path(__file__).parent / "best_model.pt"
# reduce the amount of short wrong segments, basically smooths everything over which is why we saw the model be pretty smooth
# might be interesting to remove and see what happens
SMOOTH_FRAMES = 15  


def load_model(device):
    # loads the ideal checkpoint for the model
    model = ChordCRNN(n_chroma=12, n_classes=25).to(device)
    ckpt = torch.load(CKPT, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def predict_chords(path, include_no_chord=False):
#    gets the output of our model for 
    device = "cuda"
    model = load_model(device)

    y, _ = librosa.load(path, sr=SR, mono=True)
    # do same preprocessing as training
    chroma = get_chroma(y, SR, HOP)  

    # run the song through the model to get the probabilities for each state
    with torch.no_grad():
        logits = model(torch.from_numpy(chroma).float().to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    probs = uniform_filter1d(probs, size=SMOOTH_FRAMES, axis=0)
    pred = probs.argmax(axis=1)

    # merge runs of identical frames into segments
    changes = np.flatnonzero(np.diff(pred)) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(pred)]

# get the (start, end, chord) tuples
    chords = []
    for s, e in zip(starts, ends):
        label = LABELS[pred[s]]
        if label == "N" and not include_no_chord:
            continue 
        chords.append((float(s * HOP / SR), float(e * HOP / SR), label))
    return chords


def main(path):
    chords = predict_chords(path)
    print(chords)


if __name__ == "__main__":
    main(sys.argv[1])