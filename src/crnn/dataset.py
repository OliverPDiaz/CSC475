from torch.utils.data import Dataset
import numpy as np
import librosa
import csv
from pathlib import Path
from tqdm import tqdm

LABELS = ["N"]
for chord in ["maj", "min"]:
    for i in range(12):
        LABELS.append(f"{librosa.midi_to_note(i, octave=False, unicode=False)}:{chord}")

def standardize_chord(chord: str):
    if(not ":" in chord): return chord
    if(chord.split(":")[1] == "7"): chord = chord.split(":")[0] + ":maj"
    if(chord.split(":")[1] == "hdim7"): chord = chord.split(":")[0] + ":min"
    return chord

def get_chroma(audio: np.ndarray, sr: int, hop_length: int):
    harmonic, _ = librosa.effects.hpss(audio)
    chroma = librosa.feature.chroma_cqt(
        y=harmonic, sr=sr, hop_length=hop_length
    )

    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    chroma: np.ndarray = chroma / np.maximum(norms, 1e-8)
    chroma = np.transpose(chroma)
    return chroma

class ChordDataset(Dataset):
    def __init__(self, labels_path, audio_dir, chroma_dir, sr=22050, hop_length=512):
        self.chroma_dir = Path(chroma_dir)
        self.audio_dir = Path(audio_dir)
        self.sr = sr
        self.hop_length = hop_length

        self.chord_times: dict[str, list[tuple[float, float, str]]] = {}
        self.song_ids = set()
        with open(labels_path, mode="r") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                song_id = row[0]
                start = float(row[1])
                end = float(row[2])
                chord = standardize_chord(row[3])

                self.song_ids.add(song_id)
                if(not song_id in self.chord_times):
                    self.chord_times[song_id] = []

                self.chord_times[song_id].append((start, end, chord))
        self.song_ids = list(self.song_ids)
        self.song_ids.sort()

        self.annotations: dict[str, list[str]] = {}
        for song_id in tqdm(self.song_ids, desc=Path(labels_path).name):
            self.chord_times[song_id].sort(key=lambda x: x[0])

            chroma_path = self.chroma_dir / f"{song_id}.npy"
            if(not chroma_path.exists()):
                try:
                    y, _ = librosa.load(self.audio_dir / f"{song_id}_mix.wav", sr=self.sr)
                except:
                    y, _ = librosa.load(self.audio_dir / f"{song_id}.wav", sr=self.sr)

                chroma = get_chroma(y, self.sr, self.hop_length)
                np.save(chroma_path, chroma)
            else:
                chroma: np.ndarray = np.load(chroma_path)

            self.annotations[song_id] = []
            for i in range(chroma.shape[0]):
                time = i * self.hop_length / self.sr
                for t in self.chord_times[song_id]:
                    if(t[0] <= time <= t[1]):
                        self.annotations[song_id].append(t[2])
                        break
                else:
                    self.annotations[song_id].append("N")

    def __len__(self):
        return len(self.song_ids)

    def __getitem__(self, idx):
        song_id = self.song_ids[idx]
        chroma_path = self.chroma_dir / f"{song_id}.npy"
        chroma = np.load(chroma_path)
        annotation = self.annotations[song_id]
        label_idx = np.array([LABELS.index(a) for a in annotation])
        one_hot = np.zeros((len(annotation), len(LABELS)), dtype=np.float32)
        one_hot[np.arange(len(annotation)), label_idx] = 1
        return (chroma, one_hot)