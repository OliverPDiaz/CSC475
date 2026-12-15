# this is kai's code so we can test on both the crnn and the template matcher
import librosa
import soundfile as sf
import numpy as np
from scipy.special import softmax
import pandas as pd

def accuracy(target, predictions):
    if not target:
        return 0.0

    def merge_intervals(annotations):
        merged = []
        for start, end, chord in sorted(annotations, key=lambda item: item[0]):
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                previous_start, previous_end, previous_chord = merged[-1]
                if previous_chord == chord:
                    merged[-1] = (previous_start, max(previous_end, end), chord)
                else:
                    merged.append((start, end, chord))
            else:
                merged.append((start, end, chord))
        return merged

    target = merge_intervals(target)
    predictions = merge_intervals(predictions)

    seconds_correct = 0.0
    i_t = 0
    i_p = 0
    while i_t < len(target) and i_p < len(predictions):
        start_t, end_t, chord_t = target[i_t]
        start_p, end_p, chord_p = predictions[i_p]

        if chord_t == chord_p:
            seconds_correct += max(0.0, min(end_t, end_p) - max(start_t, start_p))

        if end_t <= end_p:
            i_t += 1
        if end_p <= end_t:
            i_p += 1

    spans = target + predictions
    if not spans:
        return 0.0
    start = min(start for start, _, _ in spans)
    end = max(end for _, end, _ in spans)
    length = max(0.0, end - start)

    if length == 0:
        return 0.0
    return max(0.0, min(1.0, seconds_correct / length))

def load_truth(csv_path):
    # loads the absolute truth
    # 
    df = pd.read_csv(csv_path)
    truth = {}
    # for each song, build tuples of (start, end, chord)
    for song_id, g in df.groupby("song_id"):
        rows = []
        for start, end, chord in zip(g.start, g.end, g.chord):
            if ":" in chord:
                root, quality = chord.split(":", 1)
                # like Kai said: 7 becomes major, hdim7 becomes minor because they're very close
                if quality == "7":
                    chord = f"{root}:maj"
                elif quality == "hdim7":
                    chord = f"{root}:min"
            rows.append((float(start), float(end), chord))
        #  sort da truth
        truth[song_id] = sorted(rows, key=lambda r: r[0])
    return truth