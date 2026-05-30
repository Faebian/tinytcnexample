from flask import Flask, request, jsonify
import io
import os
import numpy as np
import pandas as pd
import torch

from dataset import EVENTS
from model import TinyTCN
from utils import peaks_from_heatmap_logits, refine_with_constraints


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NORM_CH_IDX = [0, 1, 2]
CH_ORDER = ["I_fixed", "I_smooth", "slope", "dx", "dy"]
BASE_FEATS = ["I_fixed", "I_smooth", "slope", "dx", "dy"]
FEAT_COLS = BASE_FEATS + ["t_norm"]

IN_CH = 6
OUT_CH = len(EVENTS)

WEIGHTS = os.getenv("TINYTCN_WEIGHTS", "weights/final.pt")
PORT = int(os.getenv("TINYTCN_PORT", "11880"))

app = Flask(__name__)
_model = None


def sliding_logits(
    model,
    X,
    t,
    win_secs=(20.0, 30.0, 40.0, 60.0, 90.0, 120.0),
    stride_sec=2.0,
    device="cpu",
):
    model.eval()

    with torch.no_grad():
        T = t.shape[0]

        if T < 8:
            return model(X)[0]

        dt = float(torch.median(torch.diff(t)).item()) if T > 1 else 0.1
        logits_full = torch.zeros((OUT_CH, T), device=device)

        for win_sec in win_secs:
            L = max(16, int(round(win_sec / max(dt, 1e-6))))
            S = max(8, int(round(stride_sec / max(dt, 1e-6))))

            if L >= T:
                logits_full += model(X)[0]
                continue

            w = torch.hann_window(L, device=device).clamp_min(1e-3)

            start = 0
            while start < T:
                end = min(T, start + L)

                logits_w = model(X[:, :, start:end])[0]
                logits_w = logits_w * w[: end - start]

                logits_full[:, start:end] += logits_w

                if end == T:
                    break

                start += S

        return logits_full


def get_model():
    global _model

    if _model is None:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(f"weights not found: {WEIGHTS}")

        _model = TinyTCN(
            in_ch=IN_CH,
            hid=64,
            levels=5,
            k=5,
            pdrop=0.1,
            out_ch=OUT_CH,
        ).to(DEVICE)

        _model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
        _model.eval()

    return _model


def preprocess_signals_df(df: pd.DataFrame):
    needed = ["t"] + BASE_FEATS
    missing = [c for c in needed if c not in df.columns]

    if missing:
        raise ValueError(f"signals.csv missing columns: {missing}")

    df = df.copy()
    df[needed] = df[needed].apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0.0, inplace=True)

    t = df["t"].to_numpy(np.float32)

    X = np.stack(
        [df[c].to_numpy(np.float32) for c in CH_ORDER],
        axis=0,
    )

    X[2] = np.nan_to_num(X[2], nan=0.0)

    for k in NORM_CH_IDX:
        mu = float(np.nanmean(X[k]))
        sd = float(np.nanstd(X[k]))

        if not np.isfinite(sd) or sd < 1e-6:
            sd = 1.0

        X[k] = (X[k] - mu) / sd

    if len(t) == 0:
        raise ValueError("signals.csv contains no rows")

    t_norm = (t - t[0]) / max(1e-6, float(t[-1] - t[0]))
    X = np.concatenate([X, t_norm[None, :]], axis=0)

    Xt = torch.from_numpy(X[None, ...]).to(DEVICE).float()
    tt = torch.from_numpy(t).to(DEVICE).float()

    return Xt, tt


def prediction_payload(name, pred_times, conf):
    payload = {
        "name": name,
        "conf": [float(c) for c in conf],
    }

    for i, event in enumerate(EVENTS):
        payload[event] = float(pred_times[i])

    return payload


def run_inference(df, name=""):
    X, t = preprocess_signals_df(df)
    model = get_model()

    with torch.no_grad():
        logits = sliding_logits(
            model,
            X,
            t,
            win_secs=(20.0, 30.0, 40.0, 60.0, 90.0, 120.0),
            stride_sec=2.0,
            device=DEVICE,
        )

        pred_times, conf = peaks_from_heatmap_logits(logits, t)

        pred_times = refine_with_constraints(
            logits,
            t,
            init_times=pred_times,
            conf=conf,
            thr=0.02,
            t0_max_frac=0.30,
            min_gaps=(1.0, 1.0, 1.0),
        )

    return prediction_payload(name, pred_times, conf)


@app.route("/infer_csv", methods=["POST"])
def infer_csv():
    try:
        name = request.form.get("name", "")
        csv_text = request.form.get("csv")

        if not csv_text:
            return jsonify({"error": "no 'csv' form field"}), 400

        df = pd.read_csv(io.StringIO(csv_text))
        return jsonify(run_inference(df, name))

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/infer_folder", methods=["POST"])
def infer_folder():
    data = request.get_json(silent=True) or {}
    video_dir = data.get("video_dir")

    if not video_dir:
        return jsonify({"error": "Missing 'video_dir'"}), 400

    csv_path = os.path.join(video_dir, "signals.csv")

    if not os.path.exists(csv_path):
        return jsonify({"error": f"Not found: {csv_path}"}), 404

    try:
        df = pd.read_csv(csv_path)
        payload = run_inference(df, name=os.path.basename(video_dir))
        payload["video_dir"] = video_dir
        return jsonify(payload)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "device": DEVICE,
        "weights": WEIGHTS,
        "events": EVENTS,
        "ok": os.path.exists(WEIGHTS),
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,
    )