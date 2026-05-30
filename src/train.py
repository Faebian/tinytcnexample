import os
import random
import numpy as np
import torch

torch.set_float32_matmul_precision("high")

from contextlib import nullcontext
from torch.utils.data import DataLoader
from tqdm import trange

from dataset import list_videos, TinyTcnDataset, EVENTS
from model import TinyTCN
from utils import (
    time_ce_loss,
    refine_with_constraints,
    peaks_from_heatmap_logits,
    label_times_from_heat,
)


SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

ROOT = os.path.join(os.getcwd(), "data")
WEIGHTS_DIR = os.path.join(os.getcwd(), "weights")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = DEVICE == "cuda"
AMP_ENABLED = USE_CUDA

IN_CH = 6
OUT_CH = len(EVENTS)
CH_WEIGHTS = tuple([1.0] * OUT_CH)


def autocast_ctx(enabled=True):
    use_amp = enabled and USE_CUDA
    return (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        if use_amp
        else nullcontext()
    )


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


def sample_crop(X, Y, t, crop_sec=40.0, p_event=1.0):
    T = t.shape[0]

    if T < 8:
        return X, Y, t

    dt = float(torch.median(torch.diff(t)).item()) if T > 1 else 0.1
    L = max(16, int(round(crop_sec / max(dt, 1e-6))))

    if L >= T:
        return X, Y, t

    present = [c for c in range(Y.shape[0]) if torch.sum(Y[c]) > 0]

    if np.random.rand() < p_event and present:
        c = int(np.random.choice(present))
        e = int(torch.argmax(Y[c]).item())

        margin = max(2, int(0.15 * L))
        pos_in_crop = np.random.randint(margin, L - margin)

        start = e - pos_in_crop
        start = max(0, min(T - L, start))
        end = start + L
    else:
        start = np.random.randint(0, T - L + 1)
        end = start + L

    return X[:, start:end], Y[:, start:end], t[start:end]


def make_model():
    return TinyTCN(
        in_ch=IN_CH,
        hid=64,
        levels=5,
        k=5,
        pdrop=0.1,
        out_ch=OUT_CH,
    ).to(DEVICE)


def train_one_fold(
    train_names,
    test_name,
    epochs=40,
    lr=1e-3,
    crop_sec=40.0,
    p_event=1.0,
    ft_epochs=10,
    use_amp=True,
):
    train_ds = TinyTcnDataset(ROOT, train_names)
    test_ds = TinyTcnDataset(ROOT, [test_name])

    pin = DEVICE == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=2,
        pin_memory=pin,
        persistent_workers=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
    )

    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    amp = use_amp and USE_CUDA
    scaler = torch.amp.GradScaler(enabled=amp)

    for _ in trange(epochs, desc=f"train({test_name})", leave=False):
        model.train()

        for batch in train_loader:
            X_full = batch["X"].to(DEVICE).float()[0]
            Y_full = batch["Y"].to(DEVICE).float()[0]
            t_full = batch["t"].to(DEVICE).float()[0]

            Xc, Yc, tc = sample_crop(
                X_full,
                Y_full,
                t_full,
                crop_sec=crop_sec,
                p_event=p_event,
            )

            Xc = Xc.unsqueeze(0)
            Yc = Yc.unsqueeze(0)
            Mc = torch.ones(1, 1, Xc.shape[-1], device=DEVICE, dtype=torch.bool)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx(amp):
                logits = model(Xc)
                loss = time_ce_loss(
                    logits,
                    Yc,
                    mask_time=Mc,
                    ch_weights=CH_WEIGHTS,
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

    if ft_epochs > 0:
        for _ in trange(ft_epochs, desc=f"finetune({test_name})", leave=False):
            model.train()

            for batch in train_loader:
                X = batch["X"].to(DEVICE).float()
                Y = batch["Y"].to(DEVICE).float()
                M = batch["mask"].to(DEVICE)

                opt.zero_grad(set_to_none=True)

                with autocast_ctx(amp):
                    logits = model(X)
                    loss = time_ce_loss(
                        logits,
                        Y,
                        mask_time=M,
                        ch_weights=CH_WEIGHTS,
                    )

                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

    fold_mae = evaluate_model(model, test_loader, test_name)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    safe_name = test_name.replace(" ", "_")
    ckpt_path = os.path.join(WEIGHTS_DIR, f"best_{safe_name}.pt")

    torch.save(model.state_dict(), ckpt_path)
    print(f"[SAVE] {ckpt_path}  (MAE={fold_mae:.3f}s)")

    return fold_mae


def evaluate_model(model, test_loader, test_name):
    model.eval()
    maes = []

    with torch.no_grad():
        for batch in test_loader:
            name = batch["name"][0]

            X = batch["X"].to(DEVICE).float()
            Y = batch["Y"][0].to(DEVICE).float()
            t = batch["t"][0].to(DEVICE).float()

            dt = float(torch.median(torch.diff(t)).item()) if t.numel() > 1 else float("nan")
            t_end = float(t[-1].item())

            print(f"[DBG] {name}: T={t.shape[-1]}  dt≈{dt:.3f}s  t_end={t_end:.1f}s")

            t_np = t.detach().cpu().numpy()
            Y_np = Y.detach().cpu().numpy()

            argms = Y_np.argmax(axis=1)
            lab_t = t_np[argms]

            label_text = " | ".join(
                f"{event}={lab_t[i]:.2f}s"
                for i, event in enumerate(EVENTS)
            )

            print(f"[LAB] name={name}  label peaks: {label_text}")

            logits_full = sliding_logits(
                model,
                X,
                t,
                win_secs=(20.0, 30.0, 40.0, 60.0, 90.0, 120.0),
                stride_sec=2.0,
                device=DEVICE,
            )

            pred_times, conf = peaks_from_heatmap_logits(logits_full, t)

            pred_times = refine_with_constraints(
                logits_full,
                t,
                init_times=pred_times,
                conf=conf,
                thr=0.02,
                t0_max_frac=0.30,
                min_gaps=(1.0, 1.0, 1.0),
            )

            tgt_times = label_times_from_heat(Y, t)

            per_event = np.abs(pred_times - tgt_times)

            event_mae_text = " | ".join(
                f"{event} {per_event[i]:.2f}s"
                for i, event in enumerate(EVENTS)
            )

            print(f"   {name}: {event_mae_text}")

            maes.append(float(per_event.mean()))

    return float(np.mean(maes)) if maes else float("nan")


def train_all_and_save(
    epochs=40,
    lr=1e-3,
    crop_sec=40.0,
    p_event=1.0,
    ft_epochs=10,
    weights_out=None,
):
    vids = list_videos(ROOT)

    if weights_out is None:
        weights_out = os.path.join(WEIGHTS_DIR, "final.pt")

    print(f"[FINAL] Training on ALL {len(vids)} videos → {weights_out}")

    train_ds = TinyTcnDataset(ROOT, vids)

    pin = DEVICE == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=2,
        pin_memory=pin,
        persistent_workers=pin,
    )

    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    amp = USE_CUDA
    scaler = torch.amp.GradScaler(enabled=amp)

    for _ in trange(epochs, desc="train(all)", leave=False):
        model.train()

        for batch in train_loader:
            X_full = batch["X"].to(DEVICE).float()[0]
            Y_full = batch["Y"].to(DEVICE).float()[0]
            t_full = batch["t"].to(DEVICE).float()[0]

            Xc, Yc, tc = sample_crop(
                X_full,
                Y_full,
                t_full,
                crop_sec=crop_sec,
                p_event=p_event,
            )

            Xc = Xc.unsqueeze(0)
            Yc = Yc.unsqueeze(0)
            Mc = torch.ones(1, 1, Xc.shape[-1], device=DEVICE, dtype=torch.bool)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx(amp):
                logits = model(Xc)
                loss = time_ce_loss(
                    logits,
                    Yc,
                    mask_time=Mc,
                    ch_weights=CH_WEIGHTS,
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

    for _ in trange(ft_epochs, desc="finetune(all)", leave=False):
        model.train()

        for batch in train_loader:
            X = batch["X"].to(DEVICE).float()
            Y = batch["Y"].to(DEVICE).float()
            M = batch["mask"].to(DEVICE)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx(amp):
                logits = model(X)
                loss = time_ce_loss(
                    logits,
                    Y,
                    mask_time=M,
                    ch_weights=CH_WEIGHTS,
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

    os.makedirs(os.path.dirname(weights_out), exist_ok=True)
    torch.save(model.state_dict(), weights_out)

    print(f"[FINAL] Saved: {weights_out}")


def main_debug_test():
    print("train starting…")
    print("Device:", DEVICE)
    print("Events:", EVENTS)

    vids = list_videos(ROOT)

    print(f"ROOT = {ROOT}")
    print(f"Found {len(vids)} videos: {vids}")

    if len(vids) == 0:
        print("No data folders found.")
        return

    ds = TinyTcnDataset(ROOT, vids)
    s = ds[0]

    X, Y, t = s["X"], s["Y"], s["t"]

    print(f"[DBG] X shape={tuple(X.shape)}")
    print(f"[DBG] Y shape={tuple(Y.shape)}")
    print(f"[DBG] T={t.shape[0]}, t[0]={float(t[0]):.3f}, t[-1]={float(t[-1]):.3f}")

    sumY = Y.sum(dim=1)
    maxY = Y.max(dim=1).values

    print(f"[DBG] label sums = {sumY.tolist()}")
    print(f"[DBG] label max  = {maxY.tolist()}")

    idx_arg = Y.argmax(dim=1)
    t_arg = t[idx_arg]

    argmax_text = " | ".join(
        f"{event}={float(t_arg[i]):.3f}s"
        for i, event in enumerate(EVENTS)
    )

    print(f"[DBG] label argmax times: {argmax_text}")

    times_lbl = label_times_from_heat(Y, t)

    norm_text = " | ".join(
        f"{event}={float(times_lbl[i]):.3f}s"
        for i, event in enumerate(EVENTS)
    )

    print(f"[DBG] label norm-decode times: {norm_text}")

    print(
        "[DBG] label->label MAE:",
        float(np.abs(times_lbl - np.array([float(x) for x in t_arg])).mean()),
    )

    one = vids[0]
    print("Overfitting single video:", one)

    mae = train_one_fold([one], one, epochs=120, lr=1e-3)
    print("[OVERFIT SELF] MAE(s):", mae)


def main():
    print("train starting…")
    print("Device:", DEVICE)
    print("Events:", EVENTS)

    vids = list_videos(ROOT)

    print(f"ROOT = {ROOT}")
    print(f"Found {len(vids)} videos: {vids[:3]}{' …' if len(vids) > 3 else ''}")

    if len(vids) == 0:
        print("No data folders found.")
        return

    all_mae = []

    for i, test_name in enumerate(vids):
        train_names = vids[:i] + vids[i + 1:]

        if not train_names:
            print("[WARN] Only one dataset found. Running self-overfit instead.")
            mae = train_one_fold([test_name], test_name, epochs=120, lr=1e-3)
        else:
            mae = train_one_fold(train_names, test_name, epochs=40, lr=1e-3)

        print(f"[LOVO] Held-out: {test_name}  MAE(s): {mae:.3f}")
        all_mae.append(mae)

    overall = float(np.mean(all_mae)) if all_mae else float("nan")

    print(f"== Overall LOVO MAE: {overall:.3f} s ==")

    out_path = os.path.join(os.getcwd(), "lovo_results.txt")

    with open(out_path, "w") as f:
        for name, mae in zip(vids, all_mae):
            f.write(f"{name}\t{mae:.3f}\n")

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    # main_debug_test()
    main()
    train_all_and_save()