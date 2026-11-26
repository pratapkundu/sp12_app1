import math
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly
import matplotlib.pyplot as plt

st.set_page_config(page_title="SP12 Audio Resampler", layout="wide")
st.title("SP12: Multi-Rate Audio Resampler & Distortion Evaluator")

uploaded_file = st.file_uploader("Upload an audio file (WAV recommended)", type=["wav", "flac", "ogg", "mp3"])

col1, col2 = st.columns(2)
with col1:
    target_sr = st.selectbox("Target Sampling Rate (Hz)", [8000, 16000, 22050, 32000, 44100, 48000], index=1)
with col2:
    test_tone_mode = st.checkbox("Or generate a 1 kHz + 12 kHz test tone (48 kHz)")

if test_tone_mode:
    orig_sr = 48000
    t = np.linspace(0, 2.0, orig_sr * 2, endpoint=False)
    # 1 kHz (preserved at 16 kHz) + 12 kHz (above 8 kHz Nyquist of 16 kHz)
    audio = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 12000 * t)
elif uploaded_file is not None:
    audio, orig_sr = sf.read(uploaded_file, always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)  # Convert to mono for clean analysis
    audio = audio.astype(np.float64)
else:
    st.info("Upload an audio file or check the test tone option to start.")
    st.stop()

# Rational resampling factor L / M
g = math.gcd(target_sr, orig_sr)
up = target_sr // g
down = orig_sr // g

resampled = resample_poly(audio, up, down)

# Round-trip back to original rate to measure distortion
roundtrip = resample_poly(resampled, down, up)
min_len = min(len(audio), len(roundtrip))
x_ref = audio[:min_len]
x_rt = roundtrip[:min_len]

err = x_ref - x_rt
mse = np.mean(err ** 2)
sig_power = np.mean(x_ref ** 2) + 1e-12
snr_db = 10 * np.log10(sig_power / (mse + 1e-12))

st.subheader("Rational Resampling Parameters & Distortion Metrics")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Input / Target Rate", f"{orig_sr} Hz → {target_sr} Hz")
m2.metric("Rational Ratio (L / M)", f"{up} / {down}")
m3.metric("Round-Trip MSE", f"{mse:.6e}")
m4.metric("Round-Trip SNR", f"{snr_db:.2f} dB")

st.subheader("Audio Playback")
p1, p2 = st.columns(2)
with p1:
    st.write(f"**Original ({orig_sr} Hz)**")
    st.audio(np.clip(audio, -1.0, 1.0), sample_rate=orig_sr)
with p2:
    st.write(f"**Resampled ({target_sr} Hz)**")
    st.audio(np.clip(resampled, -1.0, 1.0), sample_rate=target_sr)

# Frequency spectrum comparison
st.subheader("Magnitude Spectrum Comparison")
fig, ax = plt.subplots(figsize=(10, 3.5))

for signal, sr, label in [(audio, orig_sr, f"Original ({orig_sr} Hz)"),
                          (resampled, target_sr, f"Resampled ({target_sr} Hz)")]:
    n = min(len(signal), 65536)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mag_db = 20 * np.log10(np.abs(np.fft.rfft(signal[:n])) / n + 1e-12)
    ax.plot(freqs, mag_db, label=label, alpha=0.85)

ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude (dB)")
ax.set_xlim(0, max(orig_sr, target_sr) / 2)
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig)
