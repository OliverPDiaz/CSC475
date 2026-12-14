import librosa
import soundfile as sf
import numpy as np
from scipy.special import softmax

import matcher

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

def from_dataset(path: str, song_id: str):
    chords = set()
    f = open(path, "r")
    rows = [x.split(",") for x in f.readlines()[1:] if x.strip()]

    annotations = []
    for row in rows:
        id, start, end, chord = row[:4]
        quality = chord.split(":")[1]
        if(quality == "hdim7"): chord = f"{chord.split(':')[0]}:min"
        if(quality == "7"): chord = f"{chord.split(':')[0]}:maj"
        if(id == song_id):
            annotations.append((float(start), float(end), chord))

    annotations.sort(key=lambda x: x[0])
    return annotations

dataset = "data/processed/test.csv"
song_id = "03_BN2-131-B_solo"

y, s_rate = librosa.load("data/audio/" + song_id + "_mix.wav")
target = from_dataset(dataset, song_id)
print(target)
chords = matcher.chord_match(y, s_rate)
print(chords)
print(accuracy(target, chords))

# y, s_rate = librosa.load("dont_stop_believin.mp3")
# chords = matcher.chord_match(y, s_rate)
# print(chords)