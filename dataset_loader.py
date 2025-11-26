import os, json, numpy as np, pickle
import torch
from torch.utils.data import Dataset

EFFECTS = ["wahwah","octaveup","overdrive","distortion","flanger","tremolo","delay"]
EFFECT_TO_IDX = {e:i for i,e in enumerate(EFFECTS)}
MAX_CHAIN = 4
PAD_CLASS = len(EFFECTS)
CHAIN_SLOT_CLASSES = len(EFFECTS) + 1

PARAM_ORDER = [
 "wahwah.damp","wahwah.minf","wahwah.maxf","wahwah.wahf",
 "octaveup.gain",
 "overdrive.th",
 "distortion.alph",
 "flanger.maxdelay_ms","flanger.fflanger",
 "tremolo.alph","tremolo.modfreq",
 "delay.delaytime","delay.gain"
]

def compute_param_stats(metadata, out_path="param_stats.pkl"):
    mins = np.full(len(PARAM_ORDER), np.inf, dtype=np.float32)
    maxs = np.full(len(PARAM_ORDER), -np.inf, dtype=np.float32)
    for it in metadata:
        pdict = it.get("params", {})
        for i,key in enumerate(PARAM_ORDER):
            eff,param = key.split(".")
            val = pdict.get(eff, {}).get(param, None)
            if val is None:
                continue
            v = float(val)
            mins[i] = min(mins[i], v)
            maxs[i] = max(maxs[i], v)
    for i in range(len(mins)):
        if mins[i] == np.inf: mins[i] = 0.0
        if maxs[i] == -np.inf: maxs[i] = 1.0
        if maxs[i] == mins[i]:
            maxs[i] = mins[i] + 1e-6
    stats = {"min":mins, "max":maxs}
    with open(out_path, "wb") as f:
        pickle.dump(stats, f)
    return stats

def load_param_stats(path="param_stats.pkl"):
    with open(path,"rb") as f:
        return pickle.load(f)

def normalize_params_vector(vec, stats):
    mins = stats["min"]
    maxs = stats["max"]
    return (vec - mins) / (maxs - mins + 1e-9)

def denormalize_params_vector(vec_norm, stats):
    mins = stats["min"]
    maxs = stats["max"]
    return vec_norm * (maxs - mins) + mins

def build_labels_from_meta_item(meta_item, stats=None):
    presence = np.zeros(len(EFFECTS), dtype=np.float32)
    chain = [-1]*MAX_CHAIN
    params = np.zeros(len(PARAM_ORDER), dtype=np.float32)

    chain_list = meta_item.get("chain", [])
    for i, eff in enumerate(chain_list[:MAX_CHAIN]):
        presence[EFFECT_TO_IDX[eff]] = 1.0
        chain[i] = EFFECT_TO_IDX[eff]

    chain_encoded = [c if c!=-1 else PAD_CLASS for c in chain]

    pdict = meta_item.get("params",{})
    for pi,k in enumerate(PARAM_ORDER):
        eff,param = k.split(".")
        if eff in pdict:
            params[pi] = float(pdict[eff].get(param, 0.0))

    if stats is not None:
        params = normalize_params_vector(params, stats)

    return presence, np.array(chain_encoded, dtype=np.int64), params

class EffectsDataset(Dataset):
    def __init__(self, feature_dir, metadata_path, feature="mel", stats_path="param_stats.pkl", compute_stats_if_missing=True):
        self.feature_dir = feature_dir
        with open(metadata_path) as f:
            self.metadata = json.load(f)
        self.feature = feature
        self.stats_path = stats_path

        if os.path.exists(stats_path):
            self.stats = load_param_stats(stats_path)
        else:
            if compute_stats_if_missing:
                self.stats = compute_param_stats(self.metadata, stats_path)
            else:
                raise FileNotFoundError("Missing param_stats.pkl")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        fname = item["file"]

        feat_path = os.path.join(self.feature_dir, fname + "_" + self.feature + ".npy")
        X = np.load(feat_path).astype(np.float32)

        X = (X - X.mean()) / (X.std() + 1e-9)
        X = np.expand_dims(X, 0)

        presence, chain, params = build_labels_from_meta_item(item, self.stats)

        return (
            torch.from_numpy(X),
            torch.from_numpy(presence),
            torch.from_numpy(chain),
            torch.from_numpy(params)
        )
