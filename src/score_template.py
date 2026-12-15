import csv
import sys
from pathlib import Path

import librosa

sys.path.insert(0, str(Path(__file__).parent / "template"))
import matcher
from scoring import accuracy, load_truth

AUDIO_DIR = Path("data/audio")
OUT_CSV = "data/processed/results_template.csv"


def main():
    truth = load_truth("data/processed/test.csv")
    song_ids = sorted(truth)

    results = []
    for i, song_id in enumerate(song_ids, 1):
        y, sr = librosa.load(AUDIO_DIR / f"{song_id}_mix.wav")
        predicted = matcher.chord_match(y, sr)
        acc = accuracy(truth[song_id], predicted)
        results.append((song_id, acc))
        print(f"[{i}/{len(song_ids)}] {song_id}  {acc:.3f}")

    mean = sum(a for _, a in results) / len(results)
    print(f"\nTemplate matcher mean accuracy over {len(results)} songs: {mean:.3f}")

    # write to results_template.csv
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["song_id", "template_acc"])
        w.writerows(results)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()