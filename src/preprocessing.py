import librosa
import jams


def load_audio(file_path):
    # Load mono audio at 22050 Hz
    audio, sr = librosa.load(file_path, sr=22050, mono=True)
    return audio, sr


def load_annotations(file_path, annotation_index=0):
    # Read one chord track from a JAMS file
    jam = jams.load(str(file_path))
    chords = jam.search(namespace="chord")[annotation_index]
    annotations = []

    for chord in chords.data:
        start = chord.time
        end = start + chord.duration
        annotations.append((start, end, chord.value))

    return sorted(annotations)


def create_windows(audio, sr, annotations, window_size=0.5):
    # Divide audio into labelled windows
    windows = []
    labels = []
    times = []
    size = int(window_size * sr)

    for i in range(0, len(audio) - size + 1, size):
        start_time = i / sr
        end_time = (i + size) / sr

        for start, end, chord in annotations:
            if start <= start_time + 1e-7 and end >= end_time - 1e-7:
                windows.append(audio[i:i + size])
                labels.append(chord)
                times.append((start_time, end_time))
                break

    return windows, labels, times
