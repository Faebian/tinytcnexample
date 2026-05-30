import torch
import numpy as np
import torch.nn.functional as F


def time_ce_loss(
    logits,
    target_heat,
    mask_time=None,
    eps=1e-8,
    ch_weights=(1.0, 1.0, 1.0, 1.0),
):
    tgt = target_heat.clamp_min(0)
    denom = tgt.sum(dim=-1, keepdim=True).clamp_min(eps)
    tgt_prob = tgt / denom

    logp = F.log_softmax(logits, dim=-1)

    if mask_time is None:
        ce_ch = -(tgt_prob * logp).sum(dim=-1)
        w = torch.tensor(ch_weights, device=logits.device, dtype=ce_ch.dtype)
        return (ce_ch * w).mean()

    m = mask_time.float()
    valid = m.sum(dim=-1).clamp_min(1.0)

    ce_ch = -((tgt_prob * logp) * m).sum(dim=-1) / valid
    w = torch.tensor(ch_weights, device=logits.device, dtype=ce_ch.dtype)

    return (ce_ch * w).mean()


def peaks_from_heatmap_logits(logits, t, beta=1.0):
    # logits: [C,T] or [1,C,T]
    if logits.dim() == 3:
        logits = logits[0]

    p = torch.softmax(beta * logits, dim=-1)
    times = (p * t.unsqueeze(0)).sum(dim=-1)
    conf = p.max(dim=-1).values

    return times.cpu().numpy(), conf.cpu().numpy()


def label_times_from_heat(Y, t, eps=1e-8):
    # Y: [C,T] in [0,1]
    denom = Y.sum(dim=-1, keepdim=True).clamp_min(eps)
    p = Y / denom
    times = (p * t.unsqueeze(0)).sum(dim=-1)

    return times.cpu().numpy()


@torch.no_grad()
def refine_with_constraints(
    logits_full: torch.Tensor,   # [4,T] or [1,4,T]
    t: torch.Tensor,             # [T]
    init_times: np.ndarray,      # [4] initial t0,t1,t2,t3
    conf: np.ndarray = None,     # [4]
    thr: float = 0.02,
    t0_max_frac: float = 0.30,
    min_gaps=(1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    Generic 4-event constraint refinement.

    Event order:
        t0 < t1 < t2 < t3

    Constraints:
        t0 occurs before t0_max_frac of the sequence.
        Each following event must be at least min_gaps[i] seconds after the previous one.
    """

    if logits_full.dim() == 3:
        logits = logits_full[0]
    else:
        logits = logits_full

    logits = logits.contiguous()

    times = init_times.astype(np.float32).copy()

    if len(times) != 4:
        raise ValueError(f"Expected 4 init times, got {len(times)}")

    if logits.shape[0] != 4:
        raise ValueError(f"Expected 4 logit channels, got {logits.shape[0]}")

    t_start = float(t[0].item())
    t_end = float(t[-1].item())
    duration = max(t_end - t_start, 1e-6)

    t0_max = t_start + t0_max_frac * duration

    gaps = list(min_gaps)
    while len(gaps) < 3:
        gaps.append(0.0)

    def pick_in_window(chan: int, start_s: float, end_s: float) -> float:
        start_s = max(t_start, start_s)
        end_s = min(t_end, end_s)

        if end_s <= start_s + 1e-6:
            return float(times[chan])

        s_idx = int(torch.searchsorted(t, torch.tensor(start_s, device=t.device)))
        e_idx = int(torch.searchsorted(t, torch.tensor(end_s, device=t.device)))
        e_idx = max(e_idx, s_idx + 1)

        window = logits[chan, s_idx:e_idx]

        if window.numel() == 0:
            return float(times[chan])

        rel = int(torch.argmax(window))
        idx = s_idx + rel

        return float(t[idx].item())

    need = False

    if conf is not None:
        if len(conf) != 4:
            raise ValueError(f"Expected 4 confidence values, got {len(conf)}")

        if any(float(c) < thr for c in conf):
            need = True

    t0p, t1p, t2p, t3p = map(float, times)

    if not (t_start <= t0p <= t0_max):
        need = True

    if not (t1p >= t0p + gaps[0]):
        need = True

    if not (t2p >= t1p + gaps[1]):
        need = True

    if not (t3p >= t2p + gaps[2]):
        need = True

    if not need:
        return times

    t0 = pick_in_window(0, t_start, t0_max)
    t1 = pick_in_window(1, t0 + gaps[0], t_end)
    t2 = pick_in_window(2, t1 + gaps[1], t_end)
    t3 = pick_in_window(3, t2 + gaps[2], t_end)

    t1 = max(t1, t0 + gaps[0])
    t2 = max(t2, t1 + gaps[1])
    t3 = max(t3, t2 + gaps[2])

    t0 = min(max(t0, t_start), t0_max)
    t1 = min(max(t1, t_start), t_end)
    t2 = min(max(t2, t_start), t_end)
    t3 = min(max(t3, t_start), t_end)

    return np.array([t0, t1, t2, t3], dtype=np.float32)