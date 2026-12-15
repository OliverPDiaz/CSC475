import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
import warnings
# Ignore librosa deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHROMA = [f"chroma_{i}" for i in range(12)]


def transpose_chord(chord, shift):
    # No-chord and unknown labels stay the same
    if chord in ("N", "X") or shift == 0:
        return chord

    # Find the root note and leave the chord quality unchanged
    root, quality = chord.split(":", 1)
    pitch = NOTES.index(root[0])

    for accidental in root[1:]:
        if accidental == "#":
            pitch += 1
        elif accidental == "b":
            pitch -= 1
        else:
            raise ValueError("Unknown chord root: " + root)

    new_root = NOTES[(pitch + shift) % 12]
    return new_root + ":" + quality


def augment_training(train):
    # Create 12 transpositions including the original
    copies = []

    for shift in range(12):
        if shift > 6:
            shift -= 12

        data = train.copy()
        data["transposition"] = shift

        if shift != 0:
            direction = "up" if shift > 0 else "down"
            data["song_id"] = train["song_id"] + f"_{abs(shift)}{direction}"

        # Shift all chroma columns by the same number of semitones
        data[CHROMA] = np.roll(train[CHROMA].to_numpy(), shift, axis=1)
        data["chord"] = train["chord"].map(lambda chord: transpose_chord(chord, shift))
        copies.append(data)

    return pd.concat(copies, ignore_index=True)


def augment_audio(train):
    audio_folder = Path("data/audio")
    train = train[["song_id", "start", "end", "chord"]].copy()
    train["transposition"] = 0

    copies = [train]

    for song_id, group in train.groupby("song_id"):
        print("Augmenting:", song_id)

        audio, sr = librosa.load(audio_folder / f"{song_id}_mix.wav", sr=22050)

        for shift in range(-5, 7):
            if shift == 0:
                continue

            direction = "up" if shift > 0 else "down"
            new_id = f"{song_id}_{abs(shift)}{direction}"

            shifted_audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=shift)
            sf.write(audio_folder / f"{new_id}.wav", shifted_audio, sr)

            data = group.copy()
            data["song_id"] = new_id
            data["transposition"] = shift
            data["chord"] = group["chord"].map(lambda chord: transpose_chord(chord, shift))
            copies.append(data)

    return pd.concat(copies, ignore_index=True)


if __name__ == "__main__":
    train = pd.read_csv("data/processed/train_original.csv")
    data = augment_audio(train)
    data.to_csv("data/processed/train_audio_augmented.csv", index=False)
