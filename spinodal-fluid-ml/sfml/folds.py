"""Grouped k-fold by initial state: all samples of one state, under every EoS, share a fold."""
import numpy as np


def state_folds(state_ids, k=5, seed=0):
    """Fold number (0..k-1) per row; states are assigned to folds in a seeded random order, sizes differ by at most one."""
    states = np.unique(state_ids)
    order = np.random.default_rng(seed).permutation(len(states))
    fold_of_state = dict(zip(states[order].tolist(), (np.arange(len(states)) % k).tolist()))
    return np.array([fold_of_state[s] for s in np.asarray(state_ids).tolist()], dtype=np.int64)


def splits(state_ids, k=5, seed=0):
    """Yield (fold, train_rows, val_rows, test_rows): test = fold j, validation = fold j+1 (mod k), training = the rest."""
    f = state_folds(state_ids, k, seed)
    for j in range(k):
        test = np.nonzero(f == j)[0]
        val = np.nonzero(f == (j + 1) % k)[0]
        train = np.nonzero((f != j) & (f != (j + 1) % k))[0]
        yield j, train, val, test


def check_disjoint(state_ids, *row_sets):
    sets = [set(np.asarray(state_ids)[r].tolist()) for r in row_sets]
    return all(not (sets[a] & sets[b]) for a in range(len(sets)) for b in range(a + 1, len(sets)))
