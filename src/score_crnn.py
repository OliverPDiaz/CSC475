import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "crnn"))
from predict import predict_chords
from scoring import accuracy, load_truth

AUDIO_DIR = Path("data/audio")
OUT_CSV = "data/processed/results_crnn.csv"


def main():
    truth = load_truth("data/processed/test.csv")
    song_ids = sorted(truth)

    results = []
    for i, song_id in enumerate(song_ids, 1):
        predicted = predict_chords(str(AUDIO_DIR / f"{song_id}_mix.wav"))
        acc = accuracy(truth[song_id], predicted)
        results.append((song_id, acc))
        print(f"[{i}/{len(song_ids)}] {song_id}  {acc:.3f}")

    mean = sum(a for _, a in results) / len(results)
    print(f"\nCRNN mean accuracy over {len(results)} songs: {mean:.3f}")

# write results to results_crnn.csv
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["song_id", "crnn_acc"])
        w.writerows(results)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()