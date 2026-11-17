"""Accent comparison by vowel shape (IDEAS.md item 15 step 5 and item 16).

Idea: a speaker's accent shows mostly in the SHAPE of their vowel space (which vowels sit where, relative
to each other), while their size (vocal-tract length) and overall pitch mostly do not. So each speaker's
vowel means are first normalised the way Lobanov (1971, JASA 49:606) did: every formant is z-scored across
that speaker's vowels. What is left is a shape. Two speakers are then compared on the vowels they share,
with both shapes normalised over that same shared set, so the distance is in z units: 0 means identical
shape, about 1 means a typical one-standard-deviation difference per formant.

What this can say: "this speaker's vowel shape is closest to that reference's". It is NOT a dialect label
on its own. It is only as good as the reference set (one speaker per accent gives a weak reference) and
it does not see consonants, stress, rhythm or intonation, which also mark accents.

Use: means = {vowel: {"F1":..,"F2":..,"F3":..,"n":count}} (the same format as vowelspace targets).
"""
import math

import numpy as np

FORMANTS = ("F1", "F2", "F3")
MIN_N = 5          # a vowel needs this many tokens to count (as on the chart)
MIN_VOWELS = 5     # fewer shared vowels than this and no comparison is made


def _usable(m, formants, min_n):
    return m is not None and m.get("n", 0) >= min_n and all(float(m.get(f, 0)) > 0 for f in formants)


def _zscore(means, vowels, formants):
    """Lobanov z-scores of log formants over the given vowels: {vowel: array(len(formants))}."""
    X = np.array([[math.log(float(means[v][f])) for f in formants] for v in vowels])
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return {v: Z[i] for i, v in enumerate(vowels)}


def compare(user, ref, formants=FORMANTS, min_n=MIN_N):
    """Shape distance between two speakers on their shared vowels.

    Returns None if fewer than MIN_VOWELS vowels are shared, else
    {"distance": z units, "per_vowel": {vowel: z units}, "n_vowels": int, "vowels": [shared vowels]}."""
    shared = sorted(v for v in user if v in ref and _usable(user[v], formants, min_n) and
                    _usable(ref[v], formants, min_n))
    if len(shared) < MIN_VOWELS:
        return None
    U = _zscore(user, shared, formants)
    R = _zscore(ref, shared, formants)
    per = {v: float(np.sqrt(np.mean((U[v] - R[v]) ** 2))) for v in shared}
    dist = float(np.sqrt(np.mean([d * d for d in per.values()])))
    return {"distance": dist, "per_vowel": per, "n_vowels": len(shared), "vowels": shared}


def rank(user, refs, formants=FORMANTS, min_n=MIN_N):
    """refs = {name: means}. Returns [(name, distance, n_vowels)] nearest first; references with too
    few shared vowels are left out (their names are in the second return value)."""
    ok, skipped = [], []
    for name, ref in refs.items():
        r = compare(user, ref, formants, min_n)
        if r is None:
            skipped.append(name)
        else:
            ok.append((name, r["distance"], r["n_vowels"]))
    return sorted(ok, key=lambda x: x[1]), skipped
