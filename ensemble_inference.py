# ensemble_inference.py
import os
import json
from typing import List, Dict, Any

import numpy as np
import torch
import librosa

# Project imports
from models import CNN2D, CRNN, TCNN, ResNetAudio
from dataset_loader import PARAM_ORDER, EFFECTS, load_param_stats

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
MODEL_BASE = "models"
LEADERBOARD_JSON = "leaderboard.json"
PARAM_STATS_PATH = "param_stats.pkl"

FEATURES_TO_USE = ["mel", "mfcc", "chroma"]
MODEL_TYPES = ["CNN2D", "CRNN", "TCNN", "ResNet"]

# Feature extraction parameters
SR = 44100
HOP = 512
MEL_N_MELS = 128
MFCC_N = 40
CHROMA_N = 12
TARGET_FRAMES = 256

# Ordering priority
ORDER_PRIORITY = {
    "wahwah": 1,
    "octaveup": 1,
    "overdrive": 2,
    "distortion": 2,
    "flanger": 3,
    "tremolo": 3,
    "delay": 4
}

############################################################
# Leaderboard weighting
############################################################

def load_leaderboard_weights(lb_path: str) -> Dict[str, float]:
    if not os.path.exists(lb_path):
        return {}
    with open(lb_path, "r") as f:
        data = json.load(f)

    weights = {}
    for entry in data:
        key = f"{entry['feature']}/{entry['model']}"
        mae = float(entry.get("param_mae", 1.0))
        weights[key] = 1.0 / (mae + 1e-6)
    return weights

############################################################
# Feature Extraction
############################################################

def denormalize_params(vec_norm: np.ndarray, stats) -> np.ndarray:
    return vec_norm * (stats["max"] - stats["min"]) + stats["min"]

def extract_feature_matrix(wav_path: str, feature: str,
                           sr=SR, hop=HOP,
                           n_mels=MEL_N_MELS, n_mfcc=MFCC_N,
                           target_frames=TARGET_FRAMES):

    y, sr = librosa.load(wav_path, sr=sr, mono=True)

    if feature == "mel":
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048,
                                           hop_length=hop, n_mels=n_mels)
        mat = librosa.power_to_db(S, ref=np.max)

    elif feature == "mfcc":
        mat = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc,
                                   hop_length=hop)

    elif feature == "chroma":
        mat = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)

    else:
        raise ValueError("Unknown feature")

    # Pad or trim frames
    if mat.shape[1] < target_frames:
        pad = target_frames - mat.shape[1]
        mat = np.pad(mat, ((0,0),(0,pad)), mode="constant")
    else:
        mat = mat[:, :target_frames]

    # Normalize
    mat = (mat - mat.mean()) / (mat.std() + 1e-9)
    return mat.astype(np.float32)

############################################################
# Model Loading
############################################################

def instantiate_model(model_name: str, feature: str):
    freq_map = {"mel": 128, "mfcc": 40, "chroma": 12}
    if model_name == "CNN2D":
        return CNN2D(in_channels=1)
    if model_name == "CRNN":
        return CRNN(in_channels=1)
    if model_name == "TCNN":
        return TCNN(in_channels=1, freq_bins=freq_map[feature])
    if model_name == "ResNet":
        return ResNetAudio()
    raise ValueError(model_name)

def load_checkpoint_path(feature: str, model_name: str) -> str:
    path = os.path.join(MODEL_BASE, feature, model_name, "best_exact_match.pth")
    return path if os.path.exists(path) else None

def load_all_models(device=DEVICE, use_weights=None):
    lb_weights = load_leaderboard_weights(LEADERBOARD_JSON)
    loaded = []

    for feat in FEATURES_TO_USE:
        for m in MODEL_TYPES:

            ckpt = load_checkpoint_path(feat, m)
            if ckpt is None:
                continue

            model = instantiate_model(m, feat).to(device)
            ck = torch.load(ckpt, map_location=device)
            state = ck.get("model_state", ck) if isinstance(ck, dict) else ck
            model.load_state_dict(state)
            model.eval()

            key = f"{feat}/{m}"
            w = 1.0

            # Priority: explicit → leaderboard → default 1.0
            if use_weights and key in use_weights:
                w = use_weights[key]
            elif key in lb_weights:
                w = lb_weights[key]

            loaded.append({
                "feature": feat,
                "model_name": m,
                "model": model,
                "weight": float(w),
                "ckpt": ckpt
            })

    return loaded

############################################################
# Fusion
############################################################

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def fuse_presence(model_outputs):
    weighted = np.zeros(len(EFFECTS), dtype=np.float32)
    total_w = 0

    for out in model_outputs:
        p = sigmoid(out["presence_logits"])
        w = out["weight"]
        weighted += p * w
        total_w += w

    return (weighted / total_w) if total_w > 0 else weighted

def fuse_chain_slots(model_outputs):
    num_slots = 4
    slot_logits = None

    for out in model_outputs:
        logits = out["chain_logits"]  # shape (4, 8)
        w = out["weight"]

        if slot_logits is None:
            slot_logits = np.zeros_like(logits, dtype=np.float64)

        slot_logits += logits * w

    preds = np.argmax(slot_logits, axis=1)
    scores = [slot_logits[i] for i in range(num_slots)]
    return preds.tolist(), scores

def resolve_duplicates_and_fill(slot_preds, slot_scores):
    pad_idx = len(EFFECTS)
    chosen = []
    used = set()

    for s in range(len(slot_preds)):
        ranked = np.argsort(-slot_scores[s])  # descending prob
        pick = pad_idx

        for idx in ranked:
            if idx == pad_idx:
                pick = idx
                break
            if idx not in used:
                used.add(idx)
                pick = idx
                break

        chosen.append(int(pick))

    return chosen

def enforce_ordering_rule(chain_slots):
    pad_idx = len(EFFECTS)
    effects_only = [c for c in chain_slots if c != pad_idx]

    named = [(i, EFFECTS[i]) for i in effects_only]
    sorted_effects = sorted(named, key=lambda x: ORDER_PRIORITY.get(x[1], 999))
    sorted_indices = [i for i, _ in sorted_effects]

    final = []
    for i in range(4):
        if i < len(sorted_indices):
            final.append(sorted_indices[i])
        else:
            final.append(pad_idx)

    return final

def fuse_params(model_outputs, stats):
    total = np.zeros(len(PARAM_ORDER), dtype=np.float32)
    total_w = 0.0

    for out in model_outputs:
        p = out["params_norm"]
        w = out["weight"]
        total += p * w
        total_w += w

    if total_w == 0:
        return np.zeros(len(PARAM_ORDER))

    avg = total / total_w
    return denormalize_params(avg, stats)

############################################################
# Filter parameters for only chain effects
############################################################

def filter_params_for_chain(params_denorm: Dict[str, float],
                            chain_names: List[str]) -> Dict[str, Dict[str, float]]:

    pad_idx = len(EFFECTS)

    filtered = {}

    for effect in chain_names:
        if effect == "PAD":
            continue

        filtered[effect] = {}
        for p in PARAM_ORDER:
            eff, knob = p.split(".")
            if eff == effect:
                filtered[effect][knob] = float(params_denorm[p])

    return filtered

############################################################
# High-level Ensemble Execution
############################################################

def run_ensemble_on_wav(wav_path: str,
                        stats_path=PARAM_STATS_PATH,
                        leaderboard_path=LEADERBOARD_JSON):

    stats = load_param_stats(stats_path)
    lb_weights = load_leaderboard_weights(leaderboard_path)

    models = load_all_models(device=DEVICE, use_weights=lb_weights)
    if len(models) == 0:
        raise RuntimeError("No trained models found.")

    # Extract features once
    feats = {ft: extract_feature_matrix(wav_path, ft) for ft in FEATURES_TO_USE}

    # Run through all models
    per_model_outputs = []
    for rec in models:
        feat = rec["feature"]
        mdl = rec["model"]
        w = rec["weight"]

        mat = feats[feat]
        X = mat[None, None, :, :]  # (1,1,F,T)
        X_t = torch.from_numpy(X).to(DEVICE)

        with torch.no_grad():
            pres_t, chain_t, params_t = mdl(X_t)

        out = {
            "feature": feat,
            "model_name": rec["model_name"],
            "weight": w,
            "presence_logits": pres_t.cpu().numpy().squeeze(),
            "chain_logits": chain_t.cpu().numpy().squeeze(),
            "params_norm": params_t.cpu().numpy().squeeze()
        }
        per_model_outputs.append(out)

    # Presence
    presence_scores = fuse_presence(per_model_outputs)
    presence_binary = (presence_scores > 0.5).astype(int)

    # Chain slots
    slot_preds, slot_scores = fuse_chain_slots(per_model_outputs)
    slot_unique = resolve_duplicates_and_fill(slot_preds, slot_scores)
    final_slots = enforce_ordering_rule(slot_unique)

    chain_names = [
        EFFECTS[idx] if idx < len(EFFECTS) else "PAD"
        for idx in final_slots
    ]

    # Params
    params_denorm_vec = fuse_params(per_model_outputs, stats)

    params_dict = {PARAM_ORDER[i]: float(params_denorm_vec[i])
                   for i in range(len(PARAM_ORDER))}

    # NEW: Only parameters of effects in the chain
    params_filtered = filter_params_for_chain(params_dict, chain_names)

    return {
        "presence_probs": presence_scores.tolist(),
        "presence_binary": presence_binary.tolist(),
        "chain_slots": final_slots,
        "chain_names": chain_names,
        "params": params_dict,
        "params_filtered": params_filtered,
        "per_model_outputs": [
            {"feature": o["feature"], "model_name": o["model_name"], "weight": o["weight"]}
            for o in per_model_outputs
        ]
    }

############################################################
# CLI
############################################################

if __name__ == "__main__":
    import argparse, pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out_json", default="ensemble_out.json")
    args = parser.parse_args()

    res = run_ensemble_on_wav(args.wav)
    pprint.pprint(res)

    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)

    print("Saved:", args.out_json)
