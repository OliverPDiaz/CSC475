import numpy as np
import pandas as pd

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
        data = train.copy()

        # Shift all chroma columns by the same number of semitones
        data[CHROMA] = np.roll(train[CHROMA].to_numpy(), shift, axis=1)
        data["chord"] = train["chord"].map(lambda chord: transpose_chord(chord, shift))
        copies.append(data)

    return pd.concat(copies, ignore_index=True)
