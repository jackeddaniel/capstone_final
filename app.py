# app.py
import streamlit as st
import subprocess
import sys
import json
import base64
from pathlib import Path
import numpy as np
import soundfile as sf

# ------------------ CONFIG ------------------
BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "images"

GUITAR_IMG = IMG_DIR / "guitar.png"
PEDAL_IMG = IMG_DIR / "pedal.png"
AMP_IMG = IMG_DIR / "amp.png"

DRY_WAV = BASE_DIR / "dry.wav"
GEN_WAV = BASE_DIR / "generated.wav"
UPLOAD_WAV = BASE_DIR / "uploaded.wav"

INF_JSON = BASE_DIR / "ui_out.json"
STEP_PREFIX = BASE_DIR / "ui_step"

BG_COLOR = "#585a5e"
TEXT_COLOR = "#ffffff"


# ------------------ HELPERS ------------------
def run_command(args):
    try:
        subprocess.run([sys.executable] + args, check=True)
        return True, ""
    except Exception as e:
        return False, str(e)


def b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def audio_uri(path):
    return f"data:audio/wav;base64,{b64(path)}"


def img_uri(path):
    mime = "image/png"
    if path.suffix.lower() in [".jpg", ".jpeg"]:
        mime = "image/jpeg"
    return f"data:{mime};base64,{b64(path)}"


def create_step_audio(chain, params, dry_path):
    try:
        from guitareffects_mod import GEcore
    except:
        return []

    ge = GEcore()
    ge.read_audiofile(str(dry_path))
    sig = np.copy(ge.signal)
    sr = ge.framerate

    outputs = []

    for idx, eff in enumerate(chain, start=1):
        fn = getattr(ge, eff, None)
        if fn:
            knobs = {
                k.split(".", 1)[1]: float(v)
                for k, v in params.items()
                if k.startswith(eff + ".")
            }
            try:
                sig = fn(sig, **knobs)
            except:
                sig = fn(sig)

        out = STEP_PREFIX.with_suffix(f".{idx}.wav")
        sf.write(out, sig, sr)
        outputs.append(out)

    return outputs


# ------------------ HTML GENERATOR ------------------
def build_html(chain, params, dry_uri, step_uris, final_uri,
               guitar_uri, pedal_uri, amp_uri):

    N = len(chain)
    cable_width = max(40, 140 - N * 20)

    css = f"""
    <style>
    body {{
        background:{BG_COLOR};
        color:{TEXT_COLOR};
        font-family: 'Inter', 'Roboto', sans-serif;
    }}
    .board {{
        display:flex;
        align-items:flex-start;
        justify-content:center;
        gap:55px;
        padding:20px 10px;
        overflow:hidden;
    }}
    .guitar-img {{ width:180px; }}
    .amp-img {{ width:200px; }}
    .pedal-img {{ width:110px; }}
    .slot {{
        text-align:center;
    }}
    .label {{
        font-size:18px;
        font-weight:600;
        margin-top:18px;
        margin-bottom:6px;
    }}
    .params {{
        list-style:none;
        padding:0;
        margin:0;
        margin-top:6px;
        font-size:13px;
        opacity:0.85;
        text-align:left;
        line-height:1.4;
    }}
    .cable {{
        width:{cable_width}px;
        height:4px;
        border-bottom:3px dashed rgba(255,255,255,0.55);
        margin-top:80px;
    }}
    img {{
        cursor:pointer;
        transition:0.15s ease;
    }}
    img:hover {{
        opacity:0.9;
        transform:translateY(-3px);
    }}
    .playing {{
        outline:4px solid white;
        border-radius:10px;
    }}
    audio {{ display:none; }}
    </style>
    """

    js = """
    <script>
    const audios = {};
    let current = null;
    function toggle(id, img) {
        const a = audios[id];
        if (!a) return;
        if (current && current !== a) {
            current.pause();
            document.getElementById(current._img)?.classList.remove("playing");
        }
        if (a.paused) {
            a.currentTime = 0;
            a.play();
            current = a;
            document.getElementById(img).classList.add("playing");
        } else {
            a.pause();
            document.getElementById(img).classList.remove("playing");
        }
    }
    function reg(id, elem, imgid) {
        audios[id] = elem;
        elem._img = imgid;
        elem.onended = () => {
            document.getElementById(imgid)?.classList.remove("playing");
            if (current === elem) current = null;
        };
    }
    </script>
    """

    html = '<div class="board">'

    html += f"""
    <div class="slot">
        <img class="guitar-img" id="img_dry"
             src="{guitar_uri}" onclick="toggle('aud_dry','img_dry')" />
        <div class="label">Dry Guitar</div>
        <audio id="aud_dry" src="{dry_uri}"></audio>
    </div>
    <div class="cable"></div>
    """

    for i, eff in enumerate(chain):
        plist = "".join(
            f"<li>• {k.split('.',1)[1]}: {float(v):.3f}</li>"
            for k,v in params.items() if k.startswith(eff+".")
        )

        html += f"""
        <div class="slot">
            <img class="pedal-img" id="img_step{i+1}"
                 src="{pedal_uri}"
                 onclick="toggle('aud_step{i+1}','img_step{i+1}')"/>
            <div class="label">{eff.capitalize()}</div>
            <ul class="params">{plist}</ul>
            <audio id="aud_step{i+1}" src="{step_uris[i]}"></audio>
        </div>
        """
        html += '<div class="cable"></div>'

    html += f"""
    <div class="slot">
        <img class="amp-img" id="img_final"
             src="{amp_uri}" onclick="toggle('aud_final','img_final')" />
        <div class="label">Final Output</div>
        <audio id="aud_final" src="{final_uri}"></audio>
    </div>
    </div>
    """

    reg = "<script>window.addEventListener('DOMContentLoaded',()=>{\n"
    reg += "reg('aud_dry',document.getElementById('aud_dry'),'img_dry');\n"
    for i in range(len(chain)):
        reg += f"reg('aud_step{i+1}',document.getElementById('aud_step{i+1}'),'img_step{i+1}');\n"
    reg += "reg('aud_final',document.getElementById('aud_final'),'img_final');\n"
    reg += "});</script>"

    return css + js + html + reg


# ------------------ STREAMLIT APP ------------------
st.set_page_config(page_title="Pedalboard Visualizer", layout="wide")

st.title("Pedalboard Analysis")

# ------------------ Upload Handling ------------------
uploaded_file = st.file_uploader("Upload an audio file to analyze", type=["wav", "mp3"])

if uploaded_file:
    with open(UPLOAD_WAV, "wb") as f:
        f.write(uploaded_file.read())
    st.success("Uploaded audio saved as uploaded.wav")
    st.audio(str(UPLOAD_WAV))

    if st.button("Run Inference on Uploaded Audio"):
        ok, err = run_command(["infer.py", "--wav", str(UPLOAD_WAV)])
        if ok:
            st.session_state.inferred = "uploaded"
            st.success("Inference completed on uploaded audio.")
        else:
            st.error(err)

st.markdown("---")

# ------------------ Existing Generate → Inference Flow ------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("Generate Sample"):
        ok, err = run_command(["sample_generator.py"])
        if ok:
            st.session_state.generated = True
            st.success("Sample generated.")
        else:
            st.error(err)

with col2:
    if st.button("Play Dry (Generated)"):
        if DRY_WAV.exists():
            st.audio(str(DRY_WAV))

with col3:
    if st.button("Play Generated"):
        if GEN_WAV.exists():
            st.audio(str(GEN_WAV))

with col4:
    if st.button("Run Inference (Generated Sample)"):
        ok, err = run_command(["infer.py", "--wav", str(GEN_WAV)])
        if ok:
            st.session_state.inferred = "generated"
            st.success("Inference complete.")
        else:
            st.error(err)

st.markdown("---")

# ------------------ Show Pedalboard ------------------
if st.session_state.get("inferred"):
    src = UPLOAD_WAV if st.session_state.inferred == "uploaded" else DRY_WAV
    final = UPLOAD_WAV if st.session_state.inferred == "uploaded" else GEN_WAV

    data = json.loads(INF_JSON.read_text())
    chain = [c for c in data["chain_names"] if c != "PAD"]
    params = data["params"]

    steps = create_step_audio(chain, params, src)

    html = build_html(
        chain,
        params,
        audio_uri(src),
        [audio_uri(p) for p in steps],
        audio_uri(final),
        img_uri(GUITAR_IMG),
        img_uri(PEDAL_IMG),
        img_uri(AMP_IMG)
    )

    st.components.v1.html(html, height=520, scrolling=False)
