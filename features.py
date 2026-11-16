import numpy as np


def extract_chroma(window, sr):
    # Apply a Hann window
    windowed = window * np.hanning(len(window))

    # Calculate the frequency spectrum
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(len(window), 1 / sr)

    chroma = np.zeros(12)

    for i in range(1, len(frequencies)):
        freq = frequencies[i]

        # Ignore very low and very high frequencies
        if freq < 65 or freq > 2000:
            continue

        # Convert frequency to MIDI note number
        midi = 69 + 12 * np.log2(freq / 440)

        # Convert MIDI note to pitch class
        pitch_class = int(round(midi)) % 12

        # Add the magnitude to the pitch class
        chroma[pitch_class] += spectrum[i]

    # Normalize chroma values
    if np.max(chroma) > 0:
        chroma = chroma / np.max(chroma)

    return chroma
