"""Stage-2 training loop: GPU-ready version of ``learn.fit`` with the same optimiser, loss, selection rule and defaults.

All clouds of a run are padded once into one tensor that lives on the compute device (``CloudStore``). A batch is a slice of that tensor,
trimmed to the longest event of the batch; augmentation (common azimuthal rotation, eta -> -eta with probability 1/2) is done on the device.
The random particle permutation of stage 1 is not repeated: the network is permutation-equivariant and ``to_features`` already shuffles.
Optional bf16 autocast (CUDA). Time per epoch (training + validation pass) and the parameter count are returned for the run JSON.
"""
import contextlib
import copy
import time

import numpy as np
import torch

from . import learn
from .models import count_params, make_model, wrap

DEFAULT = dict(learn.DEFAULT, eval_batch=64, amp=False)


def resolve_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(name)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class CloudStore:
    """Padded clouds (n_events, n_max, F) and their lengths, held on ``device``."""

    def __init__(self, feats, device):
        self.device = device
        lengths = np.array([len(f) for f in feats], dtype=np.int64)
        n_max, width = max(1, int(lengths.max())), feats[0].shape[1]
        X = np.zeros((len(feats), n_max, width), dtype=np.float32)
        for i, f in enumerate(feats):
            X[i, :len(f)] = f
        self.X = torch.from_numpy(X).to(device)
        self.L = torch.from_numpy(lengths).to(device)
        self.L_cpu = lengths

    def __len__(self):
        return len(self.L_cpu)

    def batch(self, idx):
        """(x, mask) for the events ``idx`` (numpy int array): x (B, m, F) with padding zeros, mask (B, m, 1) bool."""
        m = max(1, int(self.L_cpu[idx].max()))
        t = torch.as_tensor(idx, device=self.device)
        mask = (torch.arange(m, device=self.device)[None, :] < self.L[t][:, None]).unsqueeze(-1)
        return self.X[t, :m] * mask, mask


def augment(x, mask, gen):
    """Common azimuthal rotation per event and eta -> -eta with probability 1/2 (padding stays zero)."""
    b = len(x)
    a = (torch.rand(b, 1, generator=gen, device=x.device) * 2 - 1) * np.pi
    flip = torch.where(torch.rand(b, 1, generator=gen, device=x.device) < 0.5, -1.0, 1.0)
    x = x.clone()
    x[:, :, 1] = wrap(x[:, :, 1] + a)
    x[:, :, 0] = x[:, :, 0] * flip
    return x * mask


def _autocast(dev, cfg):
    if cfg.get("amp") and dev.type in ("cuda", "cpu"):
        return torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _scores(model, store, idx, cfg, gen=None):
    """s = logit_1 - logit_0 for the store rows ``idx``; with ``gen`` the batch is augmented first (training)."""
    x, mask = store.batch(idx)
    if gen is not None:
        x = augment(x, mask, gen)
    with _autocast(store.device, cfg):
        out = model(x, mask)
    out = out.float()
    return out[:, 1] - out[:, 0]


def fit(store, train, val, cfg, flags, seed, pairs=False):
    """Train on ``train`` = (rows, labels), select on ``val`` (validation loss only). ``rows`` index the store. Returns (model, history, info).

    ``pairs=True`` (Siamese diagnostic of stage 1): ``rows`` is (m, 2), label 1 means the first row of a pair is the positive class; the same network
    scores both clouds (independent augmentation) and the pair logit is s(first) - s(second), antisymmetric in the order, trained with BCE."""
    if cfg.get("epochs", 0) < 1:
        raise ValueError("cfg['epochs'] must be >= 1")
    torch.set_num_threads(cfg["threads"])
    dev = store.device
    model = make_model(cfg, flags, seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", learn.DEFAULT["weight_decay"]))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    best, best_state, bad, hist = np.inf, None, 0, []
    for epoch in range(cfg["epochs"]):
        _sync(dev)
        t0 = time.perf_counter()
        losses = []
        for phase, (rows, labels) in ((0, train), (1, val)):
            model.train(phase == 0)
            tot, cnt = 0.0, 0
            for b in learn._batches(len(rows), cfg["batch"], rng if phase == 0 else None):
                if pairs:
                    r2 = rows[b]
                    target = torch.as_tensor(labels[b], dtype=torch.float32, device=dev)
                else:
                    x, mask = store.batch(rows[b])
                    target = torch.as_tensor(labels[b], dtype=torch.long, device=dev)
                    if phase == 0:
                        x = augment(x, mask, gen)
                with torch.set_grad_enabled(phase == 0):
                    if pairs:
                        g = gen if phase == 0 else None
                        logit = _scores(model, store, r2[:, 0], cfg, g) - _scores(model, store, r2[:, 1], cfg, g)
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
                    else:
                        with _autocast(dev, cfg):
                            out = model(x, mask)
                        loss = torch.nn.functional.cross_entropy(out.float(), target)
                    if phase == 0:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                if not torch.isfinite(loss):
                    raise ArithmeticError("non-finite loss")
                tot += float(loss.detach()) * len(b)
                cnt += len(b)
            losses.append(tot / cnt)
        _sync(dev)
        hist.append(dict(epoch=epoch + 1, train_loss=losses[0], val_loss=losses[1], seconds=time.perf_counter() - t0))
        if losses[1] < best:
            best, best_state, bad = losses[1], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = dict(params=count_params(model), epoch_seconds=float(np.mean([h["seconds"] for h in hist])),
                peak_gpu_mb=float(torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None)
    return model, hist, info


def predict_pairs(model, store, pairs, cfg):
    """Pair logit s(first) - s(second); the per-clouds scores are rotation averaged exactly as in ``predict`` (the difference is linear)."""
    pairs = np.asarray(pairs)
    u, inv = np.unique(pairs.ravel(), return_inverse=True)
    s = predict(model, store, u, cfg)[inv].reshape(pairs.shape)
    return s[:, 0] - s[:, 1]


def predict(model, store, rows, cfg):
    """Event score s = logit_1 - logit_0 averaged over ``rotations`` common azimuthal rotations."""
    dev = store.device
    out = np.zeros(len(rows))
    with torch.no_grad():
        for angle in np.arange(cfg["rotations"]) * 2 * np.pi / cfg["rotations"]:
            for b in learn._batches(len(rows), cfg["eval_batch"]):
                x, mask = store.batch(rows[b])
                x = x.clone()
                x[:, :, 1] = wrap(x[:, :, 1] + float(angle))
                with _autocast(dev, cfg):
                    o = model(x * mask, mask)
                o = o.float()
                out[b] += (o[:, 1] - o[:, 0]).cpu().numpy() / cfg["rotations"]
    return out
