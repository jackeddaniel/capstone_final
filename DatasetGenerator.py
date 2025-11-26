import os
import json
import random
import numpy as np
import soundfile as sf
from guitareffects_mod import GEcore

# ==============================================
# CONFIGURATION
# ==============================================
DRY_PATH = "audiofiles"
OUTPUT_PATH = "processed_dataset_v2"
os.makedirs(OUTPUT_PATH, exist_ok=True)

TOTAL_SAMPLES = 25000
CHAIN_LENGTH_RANGE = (1, 4)
DRY_WET_RANGE = (0.7, 1.0)

# Weighted probability for each pedal (realistic usage)
EFFECT_WEIGHTS = {
    "wahwah": 0.06,
    "octaveup": 0.08,
    "overdrive": 0.22,
    "distortion": 0.22,
    "flanger": 0.12,
    "tremolo": 0.10,
    "delay": 0.20
}

# ==============================================
# REALISTIC PEDALBOARD ORDERING RULES
# ==============================================
PEDAL_ORDER_PRIORITY = {
    "wahwah": 1,
    "octaveup": 2,
    "overdrive": 3,
    "distortion": 4,
    "flanger": 5,
    "tremolo": 6,
    "delay": 7
}

def sort_chain_realistically(chain):
    return sorted(chain, key=lambda eff: PEDAL_ORDER_PRIORITY[eff])

# ==============================================
# PARAMETER RANGES — MATCH GEcore EXACTLY
# ==============================================
PARAM_RANGES = {
    "delay": {
        "delaytime": ("log", 40, 900),
        "gain": ("lin", 0.15, 0.8),
    },
    "flanger": {
        "maxdelay_ms": ("lin", 1.0, 10.0),
        "fflanger": ("lin", 0.1, 0.5),
        "gain": ("lin", 0.3, 0.7)
    },
    "overdrive": {
        "th": ("lin", 0.15, 0.65)
    },
    "distortion": {
        "alph": ("lin", 1.0, 5.0)
    },
    "tremolo": {
        "alph": ("lin", 0.2, 0.9),
        "modfreq": ("log", 1.0, 12.0)
    },
    "wahwah": {
        "damp": ("lin", 0.05, 0.65),
        "minf": ("log", 250, 500),
        "maxf": ("log", 1500, 4500),
        "wahf": ("log", 800, 3500)
    },
    "octaveup": {
        "gain": ("lin", 0.2, 0.85)
    }
}

# ==============================================
# PARAMETER SAMPLING HELPERS
# ==============================================
def sample_param(mode, low, high):
    if mode == "lin":
        return round(random.uniform(low, high), 4)
    else:
        return round(np.exp(random.uniform(np.log(low), np.log(high))), 4)

def random_params(effect):
    params = {}
    for p, (mode, low, high) in PARAM_RANGES[effect].items():
        params[p] = sample_param(mode, low, high)
    return params

# ==============================================
# EFFECT CHAIN SAMPLING WITH ORDER RULES
# ==============================================
def random_effect_chain():
    length = random.randint(*CHAIN_LENGTH_RANGE)

    chosen = random.choices(
        population=list(EFFECT_WEIGHTS.keys()),
        weights=list(EFFECT_WEIGHTS.values()),
        k=length
    )

    # remove duplicates
    chosen = list(dict.fromkeys(chosen))

    return sort_chain_realistically(chosen)

# ==============================================
# DSP PROCESSING
# ==============================================
def apply_chain(ge, signal, chain, knobset):
    y = np.copy(signal)

    # headroom protection
    if "distortion" in chain or "overdrive" in chain:
        y *= 0.5

    for eff in chain:
        func = getattr(ge, eff)
        y = func(y, **knobset[eff])

    return y

# ==============================================
# MAIN GENERATOR
# ==============================================
metadata = []
ge = GEcore()

dry_files = [f for f in os.listdir(DRY_PATH) if f.lower().endswith(".wav")]
print(f"Found {len(dry_files)} dry sources.\n")

counter = 0

while counter < TOTAL_SAMPLES:
    dry_file = random.choice(dry_files)
    dry_path = os.path.join(DRY_PATH, dry_file)

    ge.read_audiofile(dry_path)
    signal = ge.signal
    sr = ge.framerate

    chain = random_effect_chain()
    knobset = {eff: random_params(eff) for eff in chain}

    wet = apply_chain(ge, signal, chain, knobset)

    mix = random.uniform(*DRY_WET_RANGE)
    final = (mix * wet + (1 - mix) * signal).astype(np.float32)

    final = ge.norm_signal(final)

    base = os.path.splitext(dry_file)[0]
    chain_name = "_".join(chain)
    out_name = f"{base}_{chain_name}_{counter}.wav"
    out_path = os.path.join(OUTPUT_PATH, out_name)

    sf.write(out_path, final, sr)

    metadata.append({
        "file": out_name,
        "chain": chain,
        "params": knobset,
        "drywet": mix
    })

    counter += 1
    if counter % 500 == 0:
        print(f"Generated {counter}/{TOTAL_SAMPLES} samples...")

with open(os.path.join(OUTPUT_PATH, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("\n=====================================")
print(f"✅ FINISHED — Generated {TOTAL_SAMPLES} samples")
print(f"📁 Output directory: {OUTPUT_PATH}")
print("=====================================\n")
