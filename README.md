# 🫀 Heart Sound Classification App  
### Using CNN + Mel Spectrograms | Streamlit Web App

This project is an end-to-end **heart sound classification web application** built with **Streamlit**, **TensorFlow**, **Librosa**, and **Matplotlib**.  
Users can upload a **2-second heart sound (.wav)** recording, and the app generates its Mel Spectrogram and classifies it into one of five cardiac conditions using a trained CNN model.

---

## 🚀 Features

### ✔️ Upload Heart Sound (.wav)
The app supports `.wav` files and automatically resamples them to **8000 Hz** and **2 seconds duration**.

### ✔️ Preprocessing Pipeline
The uploaded audio undergoes:
- Resampling → 8000 Hz  
- Trimming/Padding → exactly 16,000 samples  
- Normalization  
- Mel Spectrogram Extraction (128 × 128)

### ✔️ Deep Learning Model (CNN)
The app loads a trained on different classical and CNN model based on the result and accuracy CNN is implemented for the further processing.


The model predicts one of the following classes:

- **AS** – Aortic Stenosis  
- **MR** – Mitral Regurgitation  
- **MS** – Mitral Stenosis  
- **MVP** – Mitral Valve Prolapse  
- **Normal**

### ✔️ Interactive Output
After prediction, the app displays:

- Predicted class  
- Model confidence  
- Bar chart of class probabilities  
- Fully rendered Mel Spectrogram visualization  

---

## 🧠 Model Inputs

The CNN expects spectrograms of shape:(1, 128, 128, 1)

