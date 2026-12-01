# 1. Tabla Resumen de Experimentos

| Etapa / Experimento | Descriptores Utilizados | Parámetros Clave (`flen`, `hop`) | Dimensiones (`n_feat`) | AUC Obtenido |
| :--- | :--- | :--- | :---: | :---: |
| **Baseline (Template original)** | Energy Entropy (`mean`, `max`) | `flen=512`, `hop=128` | 2 | `0.516` |
| **Experimento 3.1** | Zero-Crossing Rate (`mean`, `max`) | `flen=512`, `hop=128` | 2 | `0.483` |
| **Experimento 3.2 (a)** | Chroma STFT (`mean` por clase) | `flen=512`, `hop=128` | 12 | `0.577` |
| **Experimento 3.2 (b)** | Chroma STFT (`mean` por clase) | `flen=2048`, `hop=128` | 12 | `0.721` |
| **Modelo Final (Sección 3.3)** | Energy Entropy + Chroma STFT + Constant-Q Chromagram (`mean`, `std`) | `flen=4096`, `hop=512` | 50 | **`0.887`** |

---

# 2. Respuestas Clave para la Evaluación Oral

## Experiment 3.1: Zero-Crossing Rate (ZCR)

* **What classification results did you achieve?**
  * Using only the Zero-Crossing Rate (mean and max across frames), the classifier achieved an **AUC = 0.483**, which is virtually equivalent to random guessing ($\text{AUC} \approx 0.50$).
* **Why do you believe the zero-crossing feature may not contribute significantly to this problem?**
  * ZCR measures the average rate of sign changes of the waveform in the time domain, which relates to overall signal noisiness/brightness or estimates the fundamental frequency ($F_0 \approx \text{ZCR}/2$) in simple **monophonic** signals. However, chords are **polyphonic** (three simultaneous notes: root, third, and fifth), and the structural difference between a major and a minor chord is only **1 semitone** in the third (4 semitones vs. 3 semitones from the root). A single time-domain zero-crossing rate cannot resolve individual harmonic intervals.
* **For what other problem do you think this feature could be useful?**
  * In speech processing, ZCR is useful for distinguishing **voiced** frames (periodic, lower ZCR) from **unvoiced** frames (noise-like fricatives/plosives, higher ZCR), as well as separating percussive/noisy audio segments from tonal ones.

---

## Experiment 3.2: Chroma STFT & Frame Length (`flen`)

* **How do the classification results change with varying frame lengths during the experimentation?**
  * Increasing `flen` from `512` to `2048` improved the model's performance substantially, raising the **AUC from 0.577 to 0.721**.
* **What hypotheses can you formulate to explain the observed variations in performance with different frame lengths?**
  * This is explained by the **time-frequency resolution trade-off** of the Short-Time Fourier Transform ($\Delta f = sr / \text{flen}$):
    * With $sr = 22050\text{ Hz}$ and `flen = 512`, the frequency bin width is $\Delta f \approx 43.07\text{ Hz}$. In low and mid octaves (where adjacent semitones are separated by only 7–15 Hz), this resolution is too coarse, causing the major third and minor third to fall into the same spectral bin.
    * Increasing to `flen = 2048` narrows the bin width to $\Delta f \approx 10.77\text{ Hz}$, providing sufficient frequency resolution to isolate the individual pitches of the chord. Since chord recordings are stationary over their 2-second duration, sacrificing temporal resolution for higher frequency resolution directly improves classification.
* **Examine the output shape of the Chroma STFT. What do you think the value of the dimensions represents?**
  * `librosa.feature.chroma_stft` outputs a matrix of shape `(12, n_frames)` (transposed to `(n_frames, 12)` in `audio_features.py` for consistency with `get_mfccs`):
    * **`12`**: Corresponds to the **12 pitch classes** (semitones: $\text{C, C\#, D, D\#, E, F, F\#, G, G\#, A, A\#, B}$) of the equal-tempered musical scale, aggregating spectral energy across all octaves.
    * **`n_frames`**: Represents the number of overlapping temporal analysis windows extracted across the duration of the audio signal.

---

0## Section 3.3: Maximizing AUC (> 0.80)

* **Musical & Signal Processing Justification (`AUC = 0.887`):**
  * **Musical foundation:** Major and minor triads share the same root and fifth, differing exclusively in the third interval (**4 semitones** for major vs. **3 semitones** for minor). Pitch-class representations (chromagrams) are the only descriptors in the course syllabus that directly capture this harmonic structure regardless of the root note or octave.
  * **Why combine `Chroma STFT` (`flen = 4096`) and `Constant-Q Chromagram` (`chroma_cqt`):**
    * `Chroma STFT` computes energy over a linearly spaced FFT frequency grid (requiring a large window like `flen = 4096`, $\Delta f \approx 5.38\text{ Hz}$, to resolve low notes).
    * `Constant-Q Chromagram` uses logarithmically spaced frequency bins matched to the geometric spacing of musical semitones, providing superior pitch resolution in lower frequencies for both guitar and piano recordings.
  * **Temporal aggregation (`mean` and `std`):** Computing both the mean and standard deviation across frames captures the sustained harmonic profile of the chord as well as its temporal envelope (attack and decay), without altering the fixed `StandardScaler` + `SVC(probability=True)` pipeline.