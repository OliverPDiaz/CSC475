import librosa
import numpy as np

def chord_templates(spacings: tuple[int]):
    templates = np.zeros((12, 12))
    for root in range(12):
        for spacing in spacings:
            templates[root][(root + spacing) % 12] = 1
    return templates

TEMPLATES = np.concatenate((
    chord_templates((0, 4, 7)),
    chord_templates((0, 3, 7)),
))
TEMPLATES_NORM = TEMPLATES / np.linalg.norm(TEMPLATES, axis=1, keepdims=True)
TEMPLATE_LABELS = []
for chord in ["maj", "min"]:
    for i in range(12):
        TEMPLATE_LABELS.append(f"{librosa.midi_to_note(i, octave=False, unicode=False)}:{chord}")
TEMPLATE_LABELS = np.array(TEMPLATE_LABELS)
    

def match_slice(y: np.ndarray, sample_rate: int | float, hop=512):
    y_harm, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sample_rate, hop_length=hop)
    rms = librosa.feature.rms(y=y_harm, hop_length=hop)[0]
    chroma = chroma * (rms > 0.1 * rms.max())

    chroma_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
    template_norms = TEMPLATES / np.linalg.norm(TEMPLATES, axis=1, keepdims=True)
    similarity: np.ndarray = np.sum(chroma_norm.T @ template_norms.T, axis=0)

    return similarity.argmax()

def chord_match(y: np.ndarray, sample_rate: int | float, hop=512):
    y_harm, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sample_rate, hop_length=hop)
    rms = librosa.feature.rms(y=y_harm, hop_length=hop)[0]
    chroma = chroma * (rms > 0.1 * rms.max())
    
    tempo, beats = librosa.beat.beat_track(y=y, sr=sample_rate, units="samples", hop_length=hop)
    beats = np.concatenate(([0], beats, [len(y)]))

    annotations = []
    for b in range(len(beats) - 1):
        start_sample, end_sample = beats[b], beats[b + 1]
        if(end_sample - start_sample <= 0):
            continue

        start_frame = librosa.time_to_frames(
            start_sample / sample_rate, sr=sample_rate, hop_length=hop
        )
        end_frame = librosa.time_to_frames(
            end_sample / sample_rate, sr=sample_rate, hop_length=hop
        )
        end_frame = min(end_frame, chroma.shape[1])
        if(end_frame <= start_frame):
            continue

        seg = chroma[:, start_frame:end_frame]
        if seg.shape[1] == 0:
            continue
        norms = np.linalg.norm(seg, axis=0, keepdims=True) + 1e-8
        sims = np.mean(TEMPLATES_NORM @ (seg / norms), axis=1)
        annotations.append((
            float(start_sample / sample_rate),
            float(end_sample / sample_rate),
            str(TEMPLATE_LABELS[sims.argmax()])
        ))

    return annotations