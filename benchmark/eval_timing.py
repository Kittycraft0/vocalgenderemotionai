"""python benchmark/eval_timing.py measure    (~1 h on CPU: the Speech Accent Archive, 110 speakers)
python benchmark/eval_timing.py evaluate   (seconds: tests every feature family against native language and
                                            against accent-of-English, with a label-shuffling baseline)

Feature families, all from the same pipeline run:
  F  formant shape: vowel means, log, Lobanov z-scores (syllabic/accent.py), the method already tested
  T  timing: syllable rate, syllable-interval median and variability, nPVI (rhythm), word duration per
     syllable, pause length and pauses per minute
  V  vowel durations: per-vowel median of the time from the vowel to the next syllable (a proxy: it includes
     the following consonants; the detector does not measure a vowel's own length)
  C  control: audio length and syllable count. If C separates the groups as well as T does, the timing result
     is a recording effect, not accent.

Raw times are saved per speaker (benchmark_data/speech_accent_archive/timing/), so features can be changed
and re-tested without another hour of measurement.

Tests: nearest other speaker shares the label (leave-one-speaker-out). Chance is estimated by shuffling the
labels 2000 times, not assumed. Feature scaling uses all speakers' features, without labels, so no label
information leaks into the distances.
"""
import glob
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
for _p in (PROJ, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402

import eval_accent_db as E  # noqa: E402
from syllabic import accent, pronounce  # noqa: E402

TIMING = os.path.join(E.DATA, "timing")
TIMING_KEYS = ["syl_rate", "int_med", "int_cv", "npvi", "word_dur_per_syl", "gap_med", "pause_frac",
               "pauses_per_min"]
CONTROL_KEYS = ["dur", "n_syl"]


def measure(items):
    import soundfile as sf
    import torch
    torch.set_num_threads(4)
    from syllabic.frontend import SR, to_16k
    from syllabic.pipeline import Pipeline, PipelineConfig
    from syllabic.whisper_words import WhisperWords, warm_up
    os.makedirs(TIMING, exist_ok=True)
    pronounce.preload()
    ww = WhisperWords("base.en", device="cpu")
    warm_up(ww)
    for spk, lang, sex, place in items:
        out = os.path.join(TIMING, spk + ".json")
        if os.path.exists(out):
            continue
        y, sr = sf.read(os.path.join(E.AUDIO, spk + ".mp3"), dtype="float32", always_2d=True)
        y16 = to_16k(y.mean(axis=1), sr)
        p = Pipeline(SR, PipelineConfig(), whisper=ww, store_seconds=len(y16) / SR + 5)
        for i in range(0, len(y16), 16000):
            p.feed16(y16[i: i + 16000])
        p.finish()
        vow = {round(float(t["t"]), 4): t["vowel"] for t in p.tokens
               if t.get("chart") in (True, "True", "1", 1)}
        raw = {
            "id": spk, "lang": lang, "sex": sex, "place": place, "dur": len(y) / sr,
            "syl": [[round(float(s.t_onset), 4), round(float(s.t_peak), 4),
                     None if s.t_end is None else round(float(s.t_end), 4),
                     vow.get(round(float(s.t_peak), 4), "")] for s in p.syllables],
            "words": [[round(float(w.start), 3), round(float(w.end), 3), int(w.n_exp), w.word]
                      for w in p.words],
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        print(f"{spk}: {raw['dur']:.0f} s, {len(raw['syl'])} syllables, {len(raw['words'])} words", flush=True)


def features(r):
    syl = sorted(r["syl"], key=lambda s: s[0])
    words = sorted(r["words"], key=lambda w: w[0])
    f = {"dur": r["dur"], "n_syl": float(len(syl))}
    on = np.array([s[0] for s in syl], dtype=float)
    span = syl[-1][1] - syl[0][1] if len(syl) > 1 else 0.0
    f["syl_rate"] = (len(syl) - 1) / span if span > 0 else np.nan
    ints = np.diff(on)
    ints = ints[(ints > 0.03) & (ints < 1.0)]
    if len(ints) > 2:
        f["int_med"] = float(np.median(ints))
        f["int_cv"] = float(ints.std() / ints.mean())
        a, b = ints[:-1], ints[1:]
        f["npvi"] = float(np.mean(100 * np.abs(a - b) / ((a + b) / 2)))
    else:
        f["int_med"] = f["int_cv"] = f["npvi"] = np.nan
    wd = [(e - s) / n for s, e, n, _ in words if n > 0 and e > s]
    f["word_dur_per_syl"] = float(np.median(wd)) if wd else np.nan
    gaps = [b[0] - a[1] for a, b in zip(words, words[1:])]
    speech = [g for g in gaps if 0 <= g < 1.5]
    f["gap_med"] = float(np.median(speech)) if speech else np.nan
    total = words[-1][1] - words[0][0] if words else 0.0
    pauses = [g for g in gaps if g > 0.3]
    f["pause_frac"] = float(sum(pauses) / total) if total > 0 else np.nan
    f["pauses_per_min"] = float(len(pauses) / (total / 60)) if total > 0 else np.nan
    return f


def vowel_profile(r):
    by = {}
    for s in r["syl"]:
        if s[3] and s[2] is not None and 0.03 < s[2] - s[0] < 1.0:
            by.setdefault(s[3], []).append(s[2] - s[0])
    return {v: (float(np.median(x)), len(x)) for v, x in by.items()}


def load_all():
    rows = []
    for fn in sorted(glob.glob(os.path.join(TIMING, "*.json"))):
        with open(fn, encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def euclid_z(X):
    """Distance on features standardised over all speakers (no labels used)."""
    X = np.array(X, dtype=float)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))


def vowel_distance(profiles):
    n = len(profiles)
    D = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            shared = sorted(v for v in profiles[i] if v in profiles[j]
                            and profiles[i][v][1] >= 2 and profiles[j][v][1] >= 2)
            if len(shared) < 5:
                continue
            a = np.log([profiles[i][v][0] for v in shared])
            b = np.log([profiles[j][v][0] for v in shared])
            a = (a - a.mean()) / (a.std() or 1)
            b = (b - b.mean()) / (b.std() or 1)
            D[i, j] = np.sqrt(np.mean((a - b) ** 2))
    return D


def formant_distance(rows):
    """F family: the same vowel-shape method as the earlier report, on the archive's means file."""
    means = {}
    for r in rows:
        fn = os.path.join(E.MEANS, r["id"] + ".json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                means[r["id"]] = json.load(f)["vowels"]
    n = len(rows)
    D = np.full((n, n), np.nan)
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if i != j and a["id"] in means and b["id"] in means:
                r = accent.compare(means[a["id"]], means[b["id"]], min_n=E.MIN_N_DB)
                if r:
                    D[i, j] = r["distance"]
    return D


def nearest(D):
    D = np.where(np.isnan(D), np.inf, D)
    np.fill_diagonal(D, np.inf)   # a speaker is never its own nearest neighbour
    nn = D.argmin(axis=1)
    ok = np.isfinite(D[np.arange(len(D)), nn])
    return nn, ok


def test(name, D, labels, mask=None, rng=np.random.default_rng(0), reps=2000):
    labels = np.array(labels)
    idx = np.arange(len(labels)) if mask is None else np.where(mask)[0]
    sub = D[np.ix_(idx, idx)]
    lab = labels[idx]
    nn, ok = nearest(sub)
    obs = np.mean(lab[nn][ok] == lab[ok])
    null = []
    for _ in range(reps):
        p = rng.permutation(lab)
        null.append(np.mean(p[nn][ok] == p[ok]))
    null = np.array(null)
    p_val = (np.sum(null >= obs) + 1) / (reps + 1)
    return obs, null.mean(), p_val, int(ok.sum())


def evaluate():
    rows = load_all()
    if not rows:
        print("no timing files yet: run `measure` first")
        return
    lang = [r["lang"] for r in rows]
    sex = [r["sex"] for r in rows]
    eng = np.array([r["lang"] == "english" for r in rows])
    grp = []
    for r in rows:
        p = r["place"].lower()
        grp.append("US" if "usa" in p else "Australia" if "australia" in p else "UK/Jamaica")
    grp = np.array(grp)
    feats = [features(r) for r in rows]
    fam = {
        "F formant shape": formant_distance(rows),
        "T timing": euclid_z([[f[k] for k in TIMING_KEYS] for f in feats]),
        "V vowel durations": vowel_distance([vowel_profile(r) for r in rows]),
        "C control (length, syllables)": euclid_z([[f[k] for k in CONTROL_KEYS] for f in feats]),
    }
    print(f"speakers: {len(rows)} (English natives {eng.sum()})\n")
    print(f"{'family':32s} {'n':>4s} {'same lang':>10s} {'chance':>8s} {'p':>7s} {'same sex':>9s} "
          f"{'English same accent':>21s} {'p':>7s}")
    for name, D in fam.items():
        obs, ch, p, n = test(name, D, lang)
        sx, _, _, _ = test(name, D, sex)
        eo, ec, ep, en = test(name, D, grp, mask=eng)
        print(f"{name:32s} {n:4d} {100 * obs:9.1f}% {100 * ch:7.1f}% {p:7.3f} {100 * sx:8.1f}% "
              f"{100 * eo:9.1f}% of {en:<2d} (chance {100 * ec:4.0f}%) {ep:7.3f}")
    print("\np = share of label shuffles that match or beat the observed hit rate (small p = real signal).")
    print("'same sex' is how often the nearest speaker shares sex: a family that mostly matches sex is a sex effect.")
    print("Control C shows what recording length and count alone can do.")


if __name__ == "__main__":
    which = sys.argv[1:] or ["measure", "evaluate"]
    items = [(s["id"], s["lang"], s["sex"], s["place"])
             for s in json.load(open(os.path.join(E.DATA, "speakers.json"), encoding="utf-8"))]
    if "measure" in which:
        measure(items)
    if "evaluate" in which:
        evaluate()
