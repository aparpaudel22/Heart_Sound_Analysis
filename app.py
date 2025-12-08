import streamlit as st
import numpy as np
import librosa
import librosa.display
import tensorflow as tf
import matplotlib.pyplot as plt

# ----------------------------
# Config from your notebook
# ----------------------------
TARGET_SR = 8000
DURATION_S = 2
N_SAMPLES = TARGET_SR * DURATION_S
N_MELS_2D = 128
TIME_FRAMES_2D = 128
N_FFT_2D = 1024
HOP_LENGTH_2D = N_SAMPLES // (TIME_FRAMES_2D - 1)

# Labels from your notebook
CLASS_LABELS = ['AS', 'MR', 'MS', 'MVP', 'Normal']

# ----------------------------
# Load trained modelsaved_models/random_forest_model.pkl
# ----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("/home/safal/ML/heart_disease/saved_models/cnn_mel_spectrogram_model.h5")

model = load_model()

# ----------------------------
# Preprocessing functions
# ----------------------------
def load_and_preprocess_audio(file, target_sr=TARGET_SR, n_samples=N_SAMPLES):
    y, sr = librosa.load(file, sr=None)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Trim/pad to exactly n_samples
    if len(y) > n_samples:
        y = y[:n_samples]
    elif len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)), mode="constant")

    # Normalize waveform
    if np.std(y) > 1e-6:
        y = (y - np.mean(y)) / np.std(y)

    return y, sr


def extract_2d_mel_spectrogram(y, sr):
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT_2D, hop_length=HOP_LENGTH_2D, n_mels=N_MELS_2D
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Force fixed shape (128, 128)
    if mel_spec_db.shape[1] < TIME_FRAMES_2D:
        pad_width = TIME_FRAMES_2D - mel_spec_db.shape[1]
        mel_spec_db = np.pad(
            mel_spec_db, ((0, 0), (0, pad_width)), 
            mode="constant", constant_values=np.min(mel_spec_db)
        )
    elif mel_spec_db.shape[1] > TIME_FRAMES_2D:
        mel_spec_db = mel_spec_db[:, :TIME_FRAMES_2D]

    return mel_spec_db[..., np.newaxis]  # shape (128,128,1)


def preprocess_for_model(file):
    y, sr = load_and_preprocess_audio(file)
    mel_spec_db = extract_2d_mel_spectrogram(y, sr)
    return np.expand_dims(mel_spec_db, axis=0), y, sr, mel_spec_db


# ----------------------------
# Streamlit App
# ----------------------------
st.title("Heart Sound Classification App ❤️🔊")
st.write("Upload a heart sound recording (.wav, 2s) to classify it using the CNN model.")

uploaded_file = st.file_uploader("Upload .wav file", type=["wav"])

if uploaded_file is not None:
    # Playback
    st.audio(uploaded_file, format="audio/wav")

    # Preprocess for CNN
    input_data, y, sr, mel_spec_db = preprocess_for_model(uploaded_file)

    # Prediction
    prediction = model.predict(input_data)
    predicted_class = np.argmax(prediction)
    confidence = prediction[0][predicted_class]

    # Results
    st.subheader("Prediction Result")
    st.write(f"**Predicted Class:** {CLASS_LABELS[predicted_class]}")
    st.write(f"**Confidence:** {confidence:.2f}")

    st.write("### Class Probabilities")
    prob_dict = {CLASS_LABELS[i]: float(prediction[0][i]) for i in range(len(CLASS_LABELS))}
    st.bar_chart(prob_dict)

    # Show Mel Spectrogram
    st.write("### Mel Spectrogram")
    fig, ax = plt.subplots()
    img = librosa.display.specshow(mel_spec_db.squeeze(), sr=sr, x_axis="time", y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.f dB")
    st.pyplot(fig)
