import librosa
import jams


def load_audio(file_path):
    audio, sr = librosa.load(file_path, sr=22050, mono=True)
    return audio, sr


def load_annotations(file_path, annotation_index=0):
    jam = jams.load(str(file_path))
    chords = jam.search(namespace="chord")[annotation_index]
    annotations = []

    for chord in chords.data:
        start = chord.time
        end = start + chord.duration
        annotations.append((start, end, chord.value))



    return sorted(annotations)


def create_windows(audio, sr, annotations):
    # divide into beat windows
    windows = []
    labels = []
    times = []
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr, units="samples", trim=False)

    # remove duplicates and sort
    beats = sorted(set(int(beat) for beat in beats if 0 <= beat <= len(audio)))

    # pair consecutive beat
    for left, right in zip(beats[:-1], beats[1:]):
        # make timestamps
        start_time = left / sr
        end_time = right / sr

        for start, end, chord in annotations:
            # align windows
            if start <= start_time + 1e-7 and end >= end_time - 1e-7:
                windows.append(audio[left:right])
                labels.append(chord)
                times.append((start_time, end_time))
                break

    return windows, labels, times
