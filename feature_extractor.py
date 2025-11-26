# feature_extractor.py
import os, json
import librosa
import numpy as np

INPUT_DIR = "processed_dataset_v2"
OUTPUT_DIR = "features"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(INPUT_DIR, "metadata.json")) as f:
    metadata = json.load(f)

SR = 44100
HOP = 512
N_MELS = 128
N_MFCC = 40
TARGET_FRAMES = 256  # fixed time dimension for models

def pad_or_trunc(mat, target_frames=TARGET_FRAMES):
    # mat shape: (freq_bins, frames)
    if mat.shape[1] >= target_frames:
        return mat[:, :target_frames]
    else:
        pad_width = target_frames - mat.shape[1]
        return np.pad(mat, ((0,0),(0,pad_width)), mode='constant')

for item in metadata:
    file = item["file"]
    path = os.path.join(INPUT_DIR, file)
    y, sr = librosa.load(path, sr=SR)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=HOP, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = pad_or_trunc(mel_db)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
    mfcc = pad_or_trunc(mfcc)

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    chroma = pad_or_trunc(chroma)

    np.save(os.path.join(OUTPUT_DIR, file + "_mel.npy"), mel_db)
    np.save(os.path.join(OUTPUT_DIR, file + "_mfcc.npy"), mfcc)
    np.save(os.path.join(OUTPUT_DIR, file + "_chroma.npy"), chroma)

print("Feature extraction complete.")
