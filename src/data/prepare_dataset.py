from pathlib import Path
import random
import pandas as pd

from src.data.preprocessing import load_audio, load_annotations, create_windows
from src.data.features import extract_chroma
from src.data.augmentation import augment_training

AUDIO_FOLDER = Path("data/audio")
ANNOTATION_FOLDER = Path("data/annotations")
OUTPUT_FOLDER = Path("data/processed")


def find_pairs():
    # match audio files with JAMS files
    audio_files = list(AUDIO_FOLDER.rglob("*.wav")) + list(AUDIO_FOLDER.rglob("*.mp3"))
    # make key filename and value folder path
    annotations = {file.stem: file for file in ANNOTATION_FOLDER.rglob("*.jams")}
    pairs = []

    for audio_file in sorted(audio_files):
        song_id = audio_file.stem
        if song_id.endswith(("_mic", "_mix")):
            # no suffix
            song_id = song_id[:-4]

        if song_id in annotations:
            pairs.append((song_id, audio_file, annotations[song_id]))

    return pairs


def split_songs(pairs):
    pairs = pairs.copy()
    random.Random(4).shuffle(pairs)
    n = len(pairs)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)

    return {
        "train": pairs[:train_end],
        "validation": pairs[train_end:val_end],
        "test": pairs[val_end:]
    }


def process_split(pairs):
    # make one row per audio window
    rows = []

    for song_id, audio_file, annotation_file in pairs:
        print("processing:", song_id)
        audio, sr = load_audio(audio_file)
        annotations = load_annotations(annotation_file)
        windows, labels, times = create_windows(audio, sr, annotations)

        for window, label, (start, end) in zip(windows, labels, times):
            # fft (not currently used)
            chroma = extract_chroma(window, sr)
            row = {"song_id": song_id, "start": start, "end": end, "chord": label}

            for i in range(12):
                row[f"chroma_{i}"] = chroma[i]

            rows.append(row)

    columns = ["song_id", "start", "end", "chord"] + [f"chroma_{i}" for i in range(12)]
    return pd.DataFrame(rows, columns=columns)


def main():
    pairs = find_pairs()
    splits = split_songs(pairs)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    for name, group in splits.items():
        data = process_split(group)

        # augment only training
        if name == "train":
            data.to_csv(OUTPUT_FOLDER / "train_original.csv", index=False)
            data = augment_training(data)

        data.to_csv(OUTPUT_FOLDER / f"{name}.csv", index=False)
        print(name, len(data), "windows")


if __name__ == "__main__":
    main()
