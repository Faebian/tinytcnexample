import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter1d


EVENTS = ["t0", "t1", "t2", "t3"]
BASE_FEATS = ["I_fixed", "I_smooth", "slope", "dx", "dy"]
LABEL_COLS = [f"heat_{e}" for e in EVENTS]


def list_videos(root):
    return sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    )


class VideoSample:
    def __init__(self, vid_dir: str):
        self.vid_dir = vid_dir

        sig_path = os.path.join(vid_dir, "signals.csv")
        lab_path = os.path.join(vid_dir, "labels_heat.csv")

        self.signals = pd.read_csv(sig_path)
        self.labels = pd.read_csv(lab_path)

        self._coerce_numeric()
        self._align_lengths()
        self._add_time_norm()
        self.meta = self._load_meta()

    def _coerce_numeric(self):
        sig_cols = ["t"] + BASE_FEATS
        lab_cols = ["t"] + LABEL_COLS

        missing_sig = [c for c in sig_cols if c not in self.signals.columns]
        missing_lab = [c for c in lab_cols if c not in self.labels.columns]

        if missing_sig:
            raise ValueError(f"Missing signal columns in {self.vid_dir}: {missing_sig}")

        if missing_lab:
            raise ValueError(f"Missing label columns in {self.vid_dir}: {missing_lab}")

        self.signals[sig_cols] = self.signals[sig_cols].apply(
            pd.to_numeric,
            errors="coerce"
        )

        self.labels[lab_cols] = self.labels[lab_cols].apply(
            pd.to_numeric,
            errors="coerce"
        )

        self.signals.replace([np.inf, -np.inf], np.nan, inplace=True)
        self.labels.replace([np.inf, -np.inf], np.nan, inplace=True)

        self.signals.fillna(0.0, inplace=True)
        self.labels.fillna(0.0, inplace=True)

    def _align_lengths(self):
        n = min(len(self.signals), len(self.labels))

        self.signals = self.signals.iloc[:n].reset_index(drop=True)
        self.labels = self.labels.iloc[:n].reset_index(drop=True)

    def _add_time_norm(self):
        t = self.signals["t"].values.astype(np.float32)

        if len(t) == 0:
            self.signals["t_norm"] = np.array([], dtype=np.float32)
            return

        t_end = float(t[-1])
        self.signals["t_norm"] = (t / max(t_end, 1e-6)).astype(np.float32)

    def _load_meta(self):
        mp = os.path.join(self.vid_dir, "meta.json")

        if not os.path.exists(mp):
            return {}

        try:
            with open(mp, "r") as f:
                return json.load(f)
        except Exception:
            return {}

    def tensorize(self):
        t = self.signals["t"].values.astype(np.float32)

        feat_cols = BASE_FEATS + ["t_norm"]

        X = self.signals[feat_cols].values.astype(np.float32).T
        Y = self.labels[LABEL_COLS].values.astype(np.float32).T

        X = np.nan_to_num(X, 0.0, 0.0, 0.0)
        Y = np.nan_to_num(Y, 0.0, 0.0, 0.0)

        Y = self._smooth_labels(Y, t)

        for i in (0, 1, 2):
            mu = float(X[i].mean())
            sd = float(X[i].std())
            X[i] = (X[i] - mu) / sd if sd > 1e-6 else (X[i] - mu)

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(t)

    def _smooth_labels(self, Y, t):
        if len(t) > 1:
            dt = float(np.median(np.diff(t)))
        else:
            dt = 0.1

        sigma_sec = 1.5
        sigma_samp = max(1, int(round(sigma_sec / max(dt, 1e-6))))

        Y = gaussian_filter1d(Y, sigma=sigma_samp, axis=1, mode="nearest")
        return np.clip(Y, 0.0, 1.0)


class TinyTcnDataset(Dataset):
    def __init__(self, root, video_dirs):
        self.samples = [
            VideoSample(os.path.join(root, d))
            for d in video_dirs
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        X, Y, t = self.samples[idx].tensorize()

        M = torch.ones(1, X.shape[1], dtype=torch.bool)

        return {
            "X": X,
            "Y": Y,
            "t": t,
            "mask": M,
            "name": os.path.basename(self.samples[idx].vid_dir),
        }