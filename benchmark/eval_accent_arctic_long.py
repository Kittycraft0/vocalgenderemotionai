"""python benchmark/eval_accent_arctic_long.py   (~20 min: 7 ARCTIC speakers x 500 sentences)

More speech per speaker for the accent test. The archive gives one ~20 s passage per speaker, which left
about 3 tokens per vowel. ARCTIC gives about 1,100 read sentences per speaker with word-level transcripts,
so this measures 500 per speaker (about 30 min of speech each) with the true words, which is faster than
Whisper on CPU. The formants and syllables are still measured by the pipeline.

Compared: 150 sentences per speaker (the earlier run, same seed) vs 500 per speaker.
Accent labels from the ARCTIC speaker list (checked on festvox.org): slt, clb, bdl, rms = US; awb = Scottish;
jmk = Canadian; ksp = Indian. One speaker per non-US accent, so only US-versus-not can be tested.
"""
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

from syllabic import accent, vowelspace  # noqa: E402

F = ("F1", "F2", "F3")
ACCENT = {"slt": "US", "clb": "US", "bdl": "US", "rms": "US", "awb": "Scottish", "jmk": "Canadian",
          "ksp": "Indian"}


def measure(spk, n):
    import bench_datasets as ds
    from eval_syllables import TruthWords, build_stream
    from syllabic.frontend import SR, to_16k
    from syllabic.pipeline import Pipeline, PipelineConfig
    items = ds.load_arctic(speakers=(spk,), max_per_speaker=n, seed=11)
    raw, words = build_stream(items)
    y = to_16k(raw, SR)
    p = Pipeline(SR, PipelineConfig(), whisper=TruthWords(words), store_seconds=len(y) / SR + 5)
    for i in range(0, len(y), 16000):
        p.feed16(y[i: i + 16000])
    p.finish()
    tgt = vowelspace.target_from_tokens(p.tokens, spk)["vowels"]
    return {v: {**{k: m[k] for k in F}, "n": m["n"]} for v, m in tgt.items()}


SAVE = os.path.join(PROJ, "benchmark_data", "arctic_long")


def run(n):
    """Each speaker is written to disk as soon as it is measured; a speaker already on disk is not re-measured."""
    import json
    os.makedirs(SAVE, exist_ok=True)
    means = {}
    for spk in ACCENT:
        path = os.path.join(SAVE, f"{spk}_{n}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                means[spk] = json.load(f)
            print(f"  {n} sentences, {spk}: loaded from disk", flush=True)
            continue
        means[spk] = measure(spk, n)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(means[spk], f, indent=1)
        print(f"  {n} sentences, {spk}: {sum(m['n'] for m in means[spk].values())} chart tokens, saved", flush=True)
    return means


def loo(means, min_n):
    """Nearest other speaker: same accent group? (US vs not)."""
    hits, rows = [], []
    for s in means:
        ranked, _ = accent.rank(means[s], {o: means[o] for o in means if o != s}, min_n=min_n)
        nb = ranked[0][0]
        same = ACCENT[nb] == ACCENT[s]
        hits.append(same)
        rows.append(f"{s} ({ACCENT[s]}) -> {nb} ({ACCENT[nb]}) {ranked[0][1]:.2f}  {'hit' if same else 'miss'}")
    return hits, rows


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [150, 500]
    for n in sizes:
        print(f"\n== {n} sentences per speaker")
        means = run(n)
        hits, rows = loo(means, min_n=5 if n == 150 else 5)
        print("  nearest other speaker, same accent group (US vs not):")
        for r in rows:
            print("   ", r)
        print(f"  hits: {sum(hits)} of {len(hits)}")
        us = [s for s in means if ACCENT[s] == "US"]
        d_us = [accent.compare(means[a], means[b])["distance"] for i, a in enumerate(us) for b in us[i + 1:]
                if accent.compare(means[a], means[b])]
        print(f"  mean distance between US speakers: {np.mean(d_us):.2f}")
        for s in means:
            if ACCENT[s] != "US":
                d = [accent.compare(means[s], means[u])["distance"] for u in us
                     if accent.compare(means[s], means[u])]
                print(f"  {s} ({ACCENT[s]}) mean distance to the US speakers: {np.mean(d):.2f}")
