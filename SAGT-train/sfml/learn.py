"""Training loops for the momentum-graph transformer.

Two modes: per-event classification (two logits, cross entropy) and a paired (Siamese) diagnostic, in which the same network scores both samples
of a pair, s(x) = logit_1 - logit_0, and the pair logit is s(a) - s(b); this is antisymmetric, so the input order carries no information.
Selection uses the validation loss only.
"""
import copy
import time

import numpy as np
import torch

from .convert import augment, rotate
from sagt import SAGTEventTransformer

DEFAULT = dict(epochs=12, patience=3, batch=32, lr=7e-4, weight_decay=0.01, threads=2,
               device="cpu", rotations=1)


def make_model(cfg, seed=0):
    torch.manual_seed(seed)
    return SAGTEventTransformer()


def _device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(name)


def _collate(xs):
    size = max(1, max(map(len, xs)))
    width = xs[0].shape[-1]
    x = torch.zeros(len(xs), size, width, dtype=torch.float32)
    mask = torch.zeros(len(xs), size, 1, dtype=torch.bool)
    for i, a in enumerate(xs):
        x[i, :len(a)] = torch.as_tensor(a, dtype=torch.float32)
        mask[i, :len(a)] = True
    return x, mask


def _batches(n, size, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    return [idx[i:i + size] for i in range(0, n, size)]


def _score(model, xs, dev):
    x, mask = _collate(xs)
    out = model(x.to(dev), mask.to(dev))
    return out[:, 1] - out[:, 0]


def fit(X, train, val, cfg, seed, pairs=False):
    """Train on ``train`` = (rows, labels) and select on ``val`` = (rows, labels); rows index the feature list X (pair rows (a, b) when
    pairs=True; label 1 means a is the positive class). Returns (model, history)."""
    if cfg.get("epochs", 0) < 1:
        raise ValueError("cfg['epochs'] must be >= 1")
    torch.set_num_threads(cfg["threads"])
    dev = _device(cfg["device"])
    model = make_model(cfg, seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", DEFAULT["weight_decay"]))
    rng = np.random.default_rng(seed)
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.perf_counter()
    for epoch in range(cfg["epochs"]):
        losses = []
        for phase, (rows, labels) in ((0, train), (1, val)):
            model.train(phase == 0)
            tot, cnt = 0.0, 0
            for b in _batches(len(rows), cfg["batch"], rng if phase == 0 else None):
                r = rows[b]
                target = torch.as_tensor(labels[b], dtype=torch.float32 if pairs else torch.long).to(dev)
                prep = (lambda i: augment(X[i], rng)) if phase == 0 else (lambda i: X[i])
                with torch.set_grad_enabled(phase == 0):
                    if pairs:
                        logit = _score(model, [prep(i) for i in r[:, 0]], dev) - _score(model, [prep(i) for i in r[:, 1]], dev)
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
                    else:
                        x, mask = _collate([prep(i) for i in r])
                        loss = torch.nn.functional.cross_entropy(model(x.to(dev), mask.to(dev)), target)
                    if phase == 0:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                if not torch.isfinite(loss):
                    raise ArithmeticError("non-finite loss")
                tot += float(loss.detach()) * len(r)
                cnt += len(r)
            losses.append(tot / cnt)
        hist.append(dict(epoch=epoch + 1, train_loss=losses[0], val_loss=losses[1], seconds=time.perf_counter() - t0))
        if losses[1] < best:
            best, best_state, bad = losses[1], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def predict(model, X, rows, cfg, pairs=False):
    """Event score s = logit_1 - logit_0 (or pair logit), averaged over ``rotations`` common azimuthal rotations."""
    dev = next(model.parameters()).device
    out = np.zeros(len(rows))
    with torch.no_grad():
        for angle in np.arange(cfg["rotations"]) * 2 * np.pi / cfg["rotations"]:
            for b in _batches(len(rows), 64):
                r = rows[b]
                if pairs:
                    s = _score(model, [rotate(X[i], angle) for i in r[:, 0]], dev) - _score(model, [rotate(X[i], angle) for i in r[:, 1]], dev)
                else:
                    s = _score(model, [rotate(X[i], angle) for i in r], dev)
                out[b] += s.cpu().numpy() / cfg["rotations"]
    return out
