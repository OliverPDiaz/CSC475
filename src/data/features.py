import numpy as np


def extract_chroma(window, sr):
    #  hann window
    windowed = window * np.hanning(len(window))

    
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(len(window), 1 / sr)

    chroma = np.zeros(12)

    for i in range(1, len(frequencies)):
        freq = frequencies[i]
        if freq < 65 or freq > 2000:
            continue
            
        midi = 69 + 12 * np.log2(freq / 440)
        pitch_class = int(round(midi)) % 12    
        chroma[pitch_class] += spectrum[i]

   # normalize
    if np.max(chroma) > 0:
        chroma = chroma / np.max(chroma)

    return chroma
