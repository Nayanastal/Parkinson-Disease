

import os, io, json, base64, warnings, time, threading, uuid
import numpy as np
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify, url_for

warnings.filterwarnings('ignore')

# ── Optional heavy deps ───────────────────────────────────
try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    print("⚠️  librosa not found → pip install librosa soundfile")

try:
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ── Async job store ───────────────────────────────────────
_job_store: dict = {}
_job_lock         = threading.Lock()
JOB_TTL           = 300   # seconds before a completed job is evicted


def _evict_old_jobs():
    """Remove jobs older than JOB_TTL seconds."""
    cutoff = time.time() - JOB_TTL
    with _job_lock:
        stale = [k for k, v in _job_store.items() if v.get("ts", 0) < cutoff]
        for k in stale:
            del _job_store[k]


def _job_set(job_id: str, data: dict):
    data["ts"] = time.time()
    with _job_lock:
        _job_store[job_id] = data


def _job_get(job_id: str):
    with _job_lock:
        return _job_store.get(job_id)


# ── Load model artifacts ──────────────────────────────────
_model          = None
_scaler         = None
_feature_names  = None
_metadata       = {}
_shap_explainer = None
_shap_bg        = None


def load_artifacts():
    global _model, _scaler, _feature_names, _metadata, _shap_explainer, _shap_bg
    try:
        _model         = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        _scaler        = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        _feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
            _metadata = json.load(f)
        print(f"✅ Model loaded: {_metadata.get('best_model','?')}")
    except FileNotFoundError:
        print("⚠️  Model not found — run python train.py first")
        return
    if HAS_SHAP:
        try:
            _shap_explainer = joblib.load(os.path.join(MODEL_DIR, "shap_explainer.pkl"))
            _shap_bg        = joblib.load(os.path.join(MODEL_DIR, "shap_background.pkl"))
            print("✅ SHAP explainer loaded")
        except FileNotFoundError:
            print("⚠️  SHAP explainer not found — run train.py with shap installed")


load_artifacts()

# ── Feature name ordering ─────────────────────────────────
FEATURE_NAMES_ORDERED = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
    'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP',
    'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
    'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
    'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE',
]


# ── Audio loader (multi-strategy waterfall) ───────────────
def _load_audio_robust(audio_bytes, sr_target=22050):
    errors = []

    try:
        y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr_target, mono=True)
        if len(y) > 0:
            return y, sr_target
    except Exception as e:
        errors.append(f"librosa: {e}")

    try:
        from pydub import AudioSegment
        for fmt in ["webm", "ogg", "mp3", "wav", "flac", "m4a", None]:
            try:
                buf = io.BytesIO(audio_bytes)
                seg = AudioSegment.from_file(buf, format=fmt) if fmt else AudioSegment.from_file(buf)
                seg = seg.set_channels(1).set_frame_rate(sr_target)
                samples  = np.array(seg.get_array_of_samples(), dtype=np.float32)
                max_val  = float(2 ** (8 * seg.sample_width - 1))
                y        = samples / max_val
                if len(y) > 0:
                    return y, sr_target
            except Exception as inner:
                errors.append(f"pydub/{fmt}: {inner}")
    except ImportError:
        errors.append("pydub: not installed")

    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        y = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=sr_target)
        if len(y) > 0:
            return y, sr_target
    except Exception as e:
        errors.append(f"soundfile: {e}")

    try:
        import scipy.io.wavfile as wavfile
        sr, data = wavfile.read(io.BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32)
        if data.max() > 1.0:
            data /= (np.iinfo(np.int16).max if data.max() < 35000 else np.iinfo(np.int32).max)
        y = librosa.resample(data, orig_sr=sr, target_sr=sr_target)
        if len(y) > 0:
            return y, sr_target
    except Exception as e:
        errors.append(f"scipy.wavfile: {e}")

    raise RuntimeError(
        "Could not decode audio.\n" + "\n".join(f"  • {e}" for e in errors)
    )


# ══════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  — now returns (features, warnings)
# ══════════════════════════════════════════════════════════
def extract_voice_features(audio_bytes, sr_target=22050):
    """
    Extract 22 voice features from raw audio bytes.
    Returns (dict of features, list of ExtractionWarning dicts).
    Warnings are raised whenever a value falls back to a hardcoded estimate
    rather than being computed from the signal.
    """
    if not HAS_LIBROSA:
        raise RuntimeError("librosa not installed — pip install librosa soundfile")

    extraction_warnings = []

    def warn(code, message, affected, level="warning"):
        extraction_warnings.append({
            "level":    level,
            "code":     code,
            "message":  message,
            "affected": affected,
        })

    y, sr = _load_audio_robust(audio_bytes, sr_target)

    # Cap to first 5 seconds — pYIN and harmonic sep scale with length
    MAX_SECS = 5
    if len(y) > sr * MAX_SECS:
        y = y[:int(sr * MAX_SECS)]

    if len(y) < sr * 0.5:
        raise ValueError(
            "Audio too short — record at least 1 second of sustained 'Ahhh…' sound."
        )

    # ── F0 via pYIN ────────────────────────────────────────
    # hop_length=1024 (2× default 512) halves the frame count → ~2× faster
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        hop_length=1024,
    )
    f0_voiced = f0[voiced_flag & ~np.isnan(f0)]

    if len(f0_voiced) < 3:
        warn(
            code     = "insufficient_voiced_frames",
            message  = (
                "Very few voiced frames detected. The microphone may have picked up too much "
                "noise, or the recording was too quiet. Fundamental frequency and all derived "
                "features are estimated from defaults — this prediction may be unreliable."
            ),
            affected = [
                "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
                "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
                "MDVP:PPQ", "Jitter:DDP", "spread1", "spread2", "PPE",
            ],
            level    = "critical",
        )
        f0_voiced = np.array([120.0, 120.0, 120.0])

    fo  = float(np.mean(f0_voiced))
    fhi = float(np.max(f0_voiced))
    flo = float(np.min(f0_voiced))

    # ── Jitter ─────────────────────────────────────────────
    periods = 1.0 / (f0_voiced + 1e-9)
    if len(periods) > 1:
        abs_diffs  = np.abs(np.diff(periods))
        jitter_abs = float(np.mean(abs_diffs))
        jitter_pct = float(jitter_abs / (np.mean(periods) + 1e-9))
        jitter_rap = float(np.mean([
            np.abs(periods[i] - np.mean(periods[max(0, i-1):i+2]))
            for i in range(1, len(periods)-1)
        ]) / (np.mean(periods) + 1e-9))
        jitter_ppq = float(np.mean([
            np.abs(periods[i] - np.mean(periods[max(0, i-2):i+3]))
            for i in range(2, len(periods)-2)
        ]) / (np.mean(periods) + 1e-9))
        jitter_ddp = float(3.0 * jitter_rap)
    else:
        jitter_abs = jitter_pct = jitter_rap = jitter_ppq = jitter_ddp = 0.0
        warn(
            code     = "jitter_fallback",
            message  = "Jitter values defaulted to 0 — not enough pitch periods in the recording.",
            affected = ["MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP"],
            level    = "warning",
        )

    # ── Shimmer ────────────────────────────────────────────
    frames     = librosa.util.frame(y, frame_length=int(sr*0.025), hop_length=int(sr*0.01))
    amplitudes = np.max(np.abs(frames), axis=0).astype(float) + 1e-9
    if len(amplitudes) > 5:
        amp_diffs    = np.abs(np.diff(amplitudes))
        shimmer      = float(np.mean(amp_diffs) / np.mean(amplitudes))
        shimmer_db   = float(20 * np.log10(1 + shimmer + 1e-9))
        shimmer_apq3 = float(np.mean([
            np.abs(amplitudes[i] - np.mean(amplitudes[max(0,i-1):i+2]))
            for i in range(1, len(amplitudes)-1)
        ]) / np.mean(amplitudes))
        shimmer_apq5 = float(np.mean([
            np.abs(amplitudes[i] - np.mean(amplitudes[max(0,i-2):i+3]))
            for i in range(2, len(amplitudes)-2)
        ]) / np.mean(amplitudes))
        shimmer_apq  = float(np.mean([
            np.abs(amplitudes[i] - np.mean(amplitudes[max(0,i-5):i+6]))
            for i in range(5, len(amplitudes)-5)
        ]) / np.mean(amplitudes))
        shimmer_dda  = float(3.0 * shimmer_apq3)
    else:
        shimmer = shimmer_db = shimmer_apq3 = shimmer_apq5 = shimmer_apq = shimmer_dda = 0.0
        warn(
            code     = "shimmer_fallback",
            message  = "Shimmer values defaulted to 0 — audio frames too short to compute amplitude variation.",
            affected = ["MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA"],
            level    = "warning",
        )

    # ── HNR / NHR ──────────────────────────────────────────
    # Use first 3s at 8kHz for harmonic sep — much faster, still valid for HNR/NHR
    sr_hnr = 8000
    y_hnr  = librosa.resample(y[:int(sr*3)], orig_sr=sr, target_sr=sr_hnr)
    harmonics = librosa.effects.harmonic(y_hnr, margin=4)
    noise     = y_hnr - harmonics
    h_power   = float(np.mean(harmonics**2) + 1e-9)
    n_power   = float(np.mean(noise**2)     + 1e-9)
    hnr       = float(10 * np.log10(h_power / n_power))
    nhr       = float(n_power / h_power)

    # ── RPDE ───────────────────────────────────────────────
    ac = np.correlate(y[:min(len(y), 2000)], y[:min(len(y), 2000)], mode='full')
    ac = ac[ac.size // 2:]
    ac /= (ac[0] + 1e-9)
    rpde = float(np.clip(-np.sum(ac[:100]**2 * np.log(ac[:100]**2 + 1e-9)) / 100, 0, 1))

    # ── DFA ────────────────────────────────────────────────
    yn     = np.cumsum(y - np.mean(y))
    scales = np.logspace(1, np.log10(max(len(yn) // 4, 11)), 10, dtype=int)
    scales = np.unique(scales[scales > 4])
    flucts = []
    for sc in scales:
        segs = [yn[i:i+sc] for i in range(0, len(yn)-sc, sc)]
        if not segs:
            continue
        f_vals = [
            np.std(s - np.polyval(np.polyfit(range(len(s)), s, 1), range(len(s))))
            for s in segs if len(s) == sc
        ]
        if f_vals:
            flucts.append(np.mean(f_vals))

    dfa_reliable = len(flucts) > 2 and len(scales[:len(flucts)]) > 2
    if dfa_reliable:
        dfa = float(np.polyfit(
            np.log(scales[:len(flucts)] + 1e-9),
            np.log(np.array(flucts) + 1e-9), 1
        )[0])
        dfa = float(np.clip(dfa, 0.3, 1.2))
    else:
        dfa = 0.7
        warn(
            code     = "dfa_fallback",
            message  = (
                "DFA exponent could not be reliably computed from this recording. "
                "A population-median value (0.7) was substituted."
            ),
            affected = ["DFA"],
            level    = "warning",
        )

    # ── Spread1 / Spread2 ───────────────────────────────────
    if len(f0_voiced) > 2:
        spread1 = float(np.percentile(f0_voiced, 2.5) - fo)
        spread2 = float(np.std(f0_voiced) / (fo + 1e-9))
    else:
        spread1, spread2 = -6.0, 0.15

    # ── D2 ─────────────────────────────────────────────────
    sig = y[:min(len(y), 1000)]
    sig = (sig - sig.mean()) / (sig.std() + 1e-9)
    tau, emb  = 5, 3
    embedded  = np.array([sig[i:i+emb*tau:tau] for i in range(len(sig)-emb*tau)])
    if len(embedded) > 10:
        dists = []
        for i in range(min(len(embedded), 50)):
            d = np.sqrt(np.sum((embedded - embedded[i])**2, axis=1))
            dists.extend(d[d > 0].tolist())
        d2 = float(np.clip(
            np.log(len([d for d in dists if d < np.median(dists)]) + 1) /
            (np.log(np.median(dists) + 1e-9) + 1e-9), 1.5, 3.5
        )) if dists else 2.3
    else:
        d2 = 2.3

    # ── PPE ─────────────────────────────────────────────────
    if len(f0_voiced) > 2:
        hist, _ = np.histogram(f0_voiced, bins=max(5, len(f0_voiced) // 3), density=True)
        hist     = hist[hist > 0] / (hist[hist > 0].sum() + 1e-9)
        ppe      = float(np.clip(-np.sum(hist * np.log2(hist + 1e-9)) / np.log2(len(hist) + 2), 0, 1))
    else:
        ppe = 0.2

    features = {
        'MDVP:Fo(Hz)':  fo,  'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo,
        'MDVP:Jitter(%)': jitter_pct, 'MDVP:Jitter(Abs)': jitter_abs,
        'MDVP:RAP': jitter_rap, 'MDVP:PPQ': jitter_ppq, 'Jitter:DDP': jitter_ddp,
        'MDVP:Shimmer': shimmer, 'MDVP:Shimmer(dB)': shimmer_db,
        'Shimmer:APQ3': shimmer_apq3, 'Shimmer:APQ5': shimmer_apq5,
        'MDVP:APQ': shimmer_apq, 'Shimmer:DDA': shimmer_dda,
        'NHR': nhr, 'HNR': hnr,
        'RPDE': rpde, 'DFA': dfa,
        'spread1': spread1, 'spread2': spread2, 'D2': d2, 'PPE': ppe,
    }
    return features, extraction_warnings


# ── Data-quality scorer ────────────────────────────────────
def _data_quality(warnings_list):
    if not warnings_list:
        return "good"
    if any(w["level"] == "critical" for w in warnings_list):
        return "poor"
    return "fair"


# ── SHAP helpers ──────────────────────────────────────────
def _extract_shap_single(sv_raw, expected_value_raw):
    if isinstance(sv_raw, list):
        sv_1d    = np.array(sv_raw[1]).flatten()
        base_val = (expected_value_raw[1]
                    if hasattr(expected_value_raw, '__len__')
                    else float(expected_value_raw))
    elif isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
        sv_1d    = sv_raw[0, :, 1]
        base_val = (expected_value_raw[1]
                    if hasattr(expected_value_raw, '__len__')
                    else float(expected_value_raw))
    else:
        sv_1d    = np.array(sv_raw).flatten()
        base_val = (float(expected_value_raw[0])
                    if hasattr(expected_value_raw, '__len__')
                    else float(expected_value_raw))
    return sv_1d[:len(_feature_names)], float(base_val)


def compute_shap_chart(X_scaled, _prediction):
    """Compute SHAP waterfall; returns base64 PNG or None."""
    if not HAS_SHAP or _shap_explainer is None:
        return None
    try:
        sv_raw           = _shap_explainer.shap_values(X_scaled)
        sv_1d, base_val  = _extract_shap_single(sv_raw, _shap_explainer.expected_value)

        exp = shap.Explanation(
            values        = sv_1d,
            base_values   = base_val,
            data          = X_scaled[0],
            feature_names = _feature_names,
        )

        PAL_BG, PAL_CARD = "#0A0D1A", "#111827"
        fig, ax = plt.subplots(figsize=(10, 7), facecolor=PAL_BG)
        ax.set_facecolor(PAL_CARD)
        shap.waterfall_plot(exp, max_display=15, show=False)
        plt.gcf().set_facecolor(PAL_BG)
        for a in plt.gcf().axes:
            a.set_facecolor(PAL_CARD)
            a.tick_params(colors="#D0E0F0")
            for spine in a.spines.values():
                spine.set_edgecolor("#1E3050")
            if a.get_xlabel(): a.xaxis.label.set_color("#D0E0F0")
            if a.get_ylabel(): a.yaxis.label.set_color("#D0E0F0")
        plt.title(
            "SHAP — Per-Feature Contributions",
            color="#D0E0F0", fontsize=11, fontweight="bold", pad=10,
        )
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=PAL_BG)
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        print(f"SHAP chart error: {e}")
        return None


# ── Clinical concern flags ────────────────────────────────
def get_concerns(fv):
    c = []
    if fv.get('MDVP:Jitter(%)', 0) > 0.006:
        c.append("Elevated pitch jitter — indicates vocal instability")
    if fv.get('MDVP:Shimmer', 0) > 0.030:
        c.append("High shimmer variation — amplitude irregularity detected")
    if fv.get('HNR', 30) < 20:
        c.append("Low harmonics-to-noise ratio — breathy or hoarse voice")
    if fv.get('PPE', 0) > 0.25:
        c.append("Elevated pitch period entropy — chaotic pitch dynamics")
    if fv.get('spread1', 0) > -5.5:
        c.append("Abnormal nonlinear spread1 — atypical frequency distribution")
    if fv.get('RPDE', 0) > 0.60:
        c.append("High RPDE — increased signal complexity")
    if fv.get('NHR', 0) > 0.025:
        c.append("Elevated noise-to-harmonics ratio")
    return c


# ── Async inference worker ────────────────────────────────
def _run_inference(job_id: str, feat_vals: dict, source: str,
                   extraction_warnings: list = None):
    """
    Runs in a daemon thread.  Writes result (or error) into _job_store.
    SHAP computation is the expensive part — this is why we thread.
    """
    try:
        arr    = pd.DataFrame([feat_vals], columns=_feature_names)
        arr_sc = _scaler.transform(arr)

        pred  = int(_model.predict(arr_sc)[0])
        proba = float(_model.predict_proba(arr_sc)[0][1])
        conf  = proba if pred == 1 else 1 - proba

        shap_img  = compute_shap_chart(arr_sc, pred)
        warnings_ = extraction_warnings or []

        result = {
            "prediction":   pred,
            "probability":  round(proba * 100, 2),
            "confidence":   round(conf  * 100, 2),
            "label":        "Parkinson's Detected" if pred == 1 else "No Parkinson's Detected",
            "status":       "positive" if pred == 1 else "negative",
            "risk_level":   "High" if proba > 0.75 else "Medium" if proba > 0.45 else "Low",
            "concerns":     get_concerns(feat_vals),
            "shap_image":   shap_img,
            "source":       source,
            "extraction_warnings": warnings_,
            "data_quality": _data_quality(warnings_),
        }
        _job_set(job_id, {"status": "done", "result": result})

    except Exception as e:
        _job_set(job_id, {"status": "error", "error": str(e)})


# ── Demo profiles ─────────────────────────────────────────
DEMO = {
    "healthy": {
        "MDVP:Fo(Hz)": 197.08,  "MDVP:Fhi(Hz)": 206.90,  "MDVP:Flo(Hz)": 192.06,
        "MDVP:Jitter(%)": 0.00289, "MDVP:Jitter(Abs)": 0.000015, "MDVP:RAP": 0.00144,
        "MDVP:PPQ": 0.00148, "Jitter:DDP": 0.00433, "MDVP:Shimmer": 0.01351,
        "MDVP:Shimmer(dB)": 0.120, "Shimmer:APQ3": 0.00679, "Shimmer:APQ5": 0.00840,
        "MDVP:APQ": 0.01012, "Shimmer:DDA": 0.02036, "NHR": 0.01347, "HNR": 24.886,
        "RPDE": 0.49694, "DFA": 0.73172, "spread1": -6.7497, "spread2": 0.12694,
        "D2": 2.2769,  "PPE": 0.17405,
    },
    "parkinsons": {
        "MDVP:Fo(Hz)": 119.99,  "MDVP:Fhi(Hz)": 157.30,  "MDVP:Flo(Hz)": 74.997,
        "MDVP:Jitter(%)": 0.00784, "MDVP:Jitter(Abs)": 0.00007, "MDVP:RAP": 0.00370,
        "MDVP:PPQ": 0.00554, "Jitter:DDP": 0.01109, "MDVP:Shimmer": 0.04374,
        "MDVP:Shimmer(dB)": 0.426, "Shimmer:APQ3": 0.02182, "Shimmer:APQ5": 0.03130,
        "MDVP:APQ": 0.02971, "Shimmer:DDA": 0.06545, "NHR": 0.02211, "HNR": 21.033,
        "RPDE": 0.61447, "DFA": 0.78475, "spread1": -5.6845, "spread2": 0.16428,
        "D2": 2.3014,  "PPE": 0.28476,
    },
}

# ── Graph manifest ────────────────────────────────────────
GRAPH_MAP = {
    "01": ("EDA — Class Distribution & Feature Stats",  "graphs/01_eda.png"),
    "02": ("Feature Correlation Matrix",                "graphs/02_correlation.png"),
    "03": ("SMOTE — Class Imbalance Correction",        "graphs/03_smote_balance.png"),
    "04": ("Feature Importance (ANOVA F-Score)",        "graphs/04_feature_importance.png"),
    "05": ("Model Performance Comparison",              "graphs/05_model_comparison.png"),
    "06": ("Matthews Correlation Coefficient",          "graphs/06_mcc_comparison.png"),
    "07": ("ROC Curves — All Models",                   "graphs/07_roc_curves.png"),
    "08": ("Confusion Matrices",                        "graphs/08_confusion_matrices.png"),
    "09": ("Cross-Validation Distribution",             "graphs/09_cv_scores.png"),
    "10": ("Summary Heatmap (incl. MCC)",               "graphs/10_summary_heatmap.png"),
    "11": ("Learning Curve — Best Model",               "graphs/11_learning_curve.png"),
    "12": ("Random Forest Feature Importance",          "graphs/12_rf_feature_importance.png"),
    "13": ("SHAP Summary Beeswarm",                     "graphs/13_shap_summary.png"),
    "14": ("SHAP Mean Absolute Importance",             "graphs/14_shap_bar.png"),
}


# ═══════════════════════════════════════════════════════════
#   ROUTES
# ═══════════════════════════════════════════════════════════
@app.route("/")
def index():
    graphs = {}
    for k, (title, static_path) in GRAPH_MAP.items():
        abs_path = os.path.join(BASE_DIR, "static", static_path)
        mtime    = int(os.path.getmtime(abs_path)) if os.path.exists(abs_path) else 0
        graphs[k] = {
            "title":  title,
            "path":   url_for("static", filename=static_path) + f"?v={mtime}",
            "exists": os.path.exists(abs_path),
        }
    return render_template(
        "index.html",
        feature_names = _feature_names or FEATURE_NAMES_ORDERED,
        metadata      = _metadata,
        graphs        = graphs,
        demo_profiles = DEMO,
        model_ready   = _model is not None,
        librosa_ready = HAS_LIBROSA,
        shap_ready    = HAS_SHAP and _shap_explainer is not None,
    )


# ── Async: submit manual features ────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if _model is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503
    try:
        data      = request.get_json()
        feat_vals = {f: float(data.get(f, 0.0)) for f in _feature_names}
        job_id    = str(uuid.uuid4())
        _job_set(job_id, {"status": "pending"})
        t = threading.Thread(
            target   = _run_inference,
            args     = (job_id, feat_vals, "manual", []),
            daemon   = True,
        )
        t.start()
        _evict_old_jobs()
        return jsonify({"job_id": job_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Async: submit audio file ──────────────────────────────
def _run_audio_job(job_id: str, audio_bytes: bytes):
    """
    Background thread: extract features → run inference → compute SHAP.
    Separated from _run_inference so the HTTP response returns immediately
    after upload, before any librosa/SHAP work begins.
    """
    try:
        # Stage 1: feature extraction (pYIN, harmonic sep, DFA — the slow parts)
        _job_set(job_id, {"status": "extracting"})
        feat_vals, extr_warnings = extract_voice_features(audio_bytes)
        feat_row = {f: float(feat_vals.get(f, 0.0)) for f in _feature_names}

        # Stage 2: model inference + SHAP
        _job_set(job_id, {"status": "inferring",
                          "extracted_features": {k: round(v, 6) for k, v in feat_vals.items()},
                          "extraction_warnings": extr_warnings})
        _run_inference(job_id, feat_row, "audio", extr_warnings)

    except Exception as e:
        _job_set(job_id, {"status": "error", "error": str(e)})


@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    if _model is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503
    if not HAS_LIBROSA:
        return jsonify({"error": "librosa not installed. pip install librosa soundfile"}), 501

    if "audio" not in request.files:
        return jsonify({"error": "No audio file in request"}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    allowed = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}
    ext     = os.path.splitext(audio_file.filename.lower())[1]
    if ext not in allowed and ext != "":
        return jsonify({"error": f"Unsupported format. Supported: {', '.join(allowed)}"}), 400

    try:
        audio_bytes = audio_file.read()
        job_id      = str(uuid.uuid4())
        # Mark pending immediately — extraction happens in the thread
        _job_set(job_id, {"status": "pending"})

        t = threading.Thread(
            target = _run_audio_job,
            args   = (job_id, audio_bytes),
            daemon = True,
        )
        t.start()
        _evict_old_jobs()

        # Return job_id instantly — no blocking extraction on the HTTP thread
        return jsonify({"job_id": job_id})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Job status poll ────────────────────────────────────────
@app.route("/job/<job_id>")
def job_status(job_id):
    _evict_old_jobs()
    job = _job_get(job_id)
    if job is None:
        return jsonify({"error": "Job not found or expired"}), 404
    return jsonify(job)


# ── Misc API ───────────────────────────────────────────────
@app.route("/api/demo/<profile>")
def demo(profile):
    if profile in DEMO:
        return jsonify(DEMO[profile])
    return jsonify({"error": "Unknown profile"}), 404


@app.route("/api/metadata")
def metadata():
    return jsonify(_metadata)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
