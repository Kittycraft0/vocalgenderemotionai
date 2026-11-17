"""python benchmark/eval_accent.py   (~6 min: measures 7 ARCTIC speakers x 150 sentences)

Does the vowel-SHAPE comparison in syllabic/accent.py separate accents, and does it ignore size?

1. Sanity: scaling every formant of a speaker by the same factor (a bigger or smaller vocal tract) must not
   change the distance at all. Checked on Hillenbrand's published vowels.
2. ARCTIC read sentences measured by this pipeline, 7 speakers. Accent labels from the ARCTIC speaker list:
   slt, clb, bdl, rms = US English; awb = Scottish; jmk = Canadian; ksp = Indian (check against the archive's
   README). Leave-one-speaker-out: each speaker is compared with the other six.
   Honest limit: there is ONE speaker for each non-US accent, so only the US-versus-not question can be
   tested, and with four US speakers the numbers are tiny. Treat them as a first look, not a validation.
3. Sex check: the same comparison should not care much about sex once size is removed. Compared pairs of
   the same sex with pairs of different sex.
4. Your own saved sessions (audio_logs/syllables_*), ranked against the seven speakers, orientation only.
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

from syllabic import accent, pronounce, vowelspace  # noqa: E402

F = ("F1", "F2", "F3")
ACCENT = {"slt": "US", "clb": "US", "bdl": "US", "rms": "US", "awb": "Scottish", "jmk": "Canadian",
          "ksp": "Indian"}
SEX = {"slt": "f", "clb": "f", "bdl": "m", "rms": "m", "awb": "m", "jmk": "m", "ksp": "m"}


def sanity():
    print("1. Size check: multiply every formant by 1.15 (a bigger vocal tract) and compare with the original")
    hm = vowelspace.load_target("hillenbrand_men_measured")["vowels"]
    scaled = {v: {**{k: m[k] * 1.15 for k in F}, "n": m["n"]} for v, m in hm.items()}
    base = {v: {**{k: m[k] for k in F}, "n": m["n"]} for v, m in hm.items()}
    r = accent.compare(base, scaled)
    print(f"   distance after the size change: {r['distance']:.6f} (should be 0)")
    v = next(iter(base))
    tweak = {**base, v: {**base[v], "F2": base[v]["F2"] * 1.3}}
    r2 = accent.compare(base, tweak)
    print(f"   one vowel's F2 raised 30%: distance {r2['distance']:.3f} (should be clearly above 0)\n")


def measure(spk):
    import bench_datasets as ds
    from eval_syllables import TruthWords, build_stream
    from syllabic.frontend import SR, to_16k
    from syllabic.pipeline import Pipeline, PipelineConfig
    items = ds.load_arctic(speakers=(spk,), max_per_speaker=150, seed=11)
    raw, words = build_stream(items)
    y = to_16k(raw, SR)
    p = Pipeline(SR, PipelineConfig(), whisper=TruthWords(words), store_seconds=len(y) / SR + 5)
    for i in range(0, len(y), 16000):
        p.feed16(y[i: i + 16000])
    p.finish()
    tgt = vowelspace.target_from_tokens(p.tokens, spk)["vowels"]
    return {v: {**{k: m[k] for k in F}, "n": m["n"]} for v, m in tgt.items()}


def loo(means):
    print("2. ARCTIC running speech, leave-one-speaker-out (nearest other speaker by vowel shape)")
    near_us = []
    own_dist, other_dist = {}, {}
    for s in means:
        others = {o: means[o] for o in means if o != s}
        ranked, skipped = accent.rank(means[s], others)
        names = [f"{n} ({ACCENT[n]}) {d:.2f}" for n, d, _ in ranked[:3]]
        print(f"   {s} ({ACCENT[s]}): nearest {', '.join(names)}" + (f" | skipped {skipped}" if skipped else ""))
        if ACCENT[s] == "US":
            near_us.append(ACCENT[ranked[0][0]] == "US")
            own_dist[s] = np.mean([d for n, d, _ in ranked if ACCENT[n] == "US"])
        other_dist[s] = np.mean([d for _, d, _ in ranked])
    print(f"   US speakers whose nearest other speaker is also US: {sum(near_us)} of {len(near_us)} "
          f"(chance is about 50%)")
    nonus = [s for s in means if ACCENT[s] != "US"]
    print("   mean distance to the other six: " + ", ".join(f"{s} {other_dist[s]:.2f}" for s in means))
    print(f"   US speakers' mean distance to the other US speakers: {np.mean(list(own_dist.values())):.2f}")
    for s in nonus:
        ranked, _ = accent.rank(means[s], {o: means[o] for o in means if o != s and ACCENT[o] == "US"})
        print(f"   {s} ({ACCENT[s]}) mean distance to the 3 US speakers: {np.mean([d for _, d, _ in ranked]):.2f}")


def sex_check(means):
    print("\n3. Same sex vs different sex (size removed by the normalisation)")
    same, diff = [], []
    keys = list(means)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            r = accent.compare(means[a], means[b])
            if r:
                (same if SEX[a] == SEX[b] else diff).append(r["distance"])
    print(f"   same sex: mean {np.mean(same):.2f} over {len(same)} pairs; "
          f"different sex: mean {np.mean(diff):.2f} over {len(diff)} pairs")


def sessions(means):
    print("\n4. Your saved sessions, ranked against the seven ARCTIC speakers (no ground truth; orientation only)")
    logs = os.path.join(PROJ, "audio_logs")
    for name in sorted(os.listdir(logs)) if os.path.isdir(logs) else []:
        base = os.path.join(logs, name)
        f = os.path.join(base, "reprocessed", "tokens.csv")
        f = f if os.path.exists(f) else os.path.join(base, "tokens.csv")
        if not name.startswith("syllables_") or not os.path.exists(f):
            continue
        toks = [t for t in vowelspace.load_tokens(f) if t["chart"] and pronounce.normalize(t["word"]) not in
                pronounce.VOCABLES and len(pronounce.normalize(t["word"])) > 1]
        tg = vowelspace.target_from_tokens(toks, name)["vowels"]
        user = {v: {**{k: m[k] for k in F}, "n": m["n"]} for v, m in tg.items()}
        ranked, skipped = accent.rank(user, means)
        if not ranked:
            print(f"   {name}: too few vowels")
            continue
        top = ", ".join(f"{n} ({ACCENT[n]}) {d:.2f}" for n, d, _ in ranked[:3])
        print(f"   {name}: {len(toks)} tokens | nearest {top}")


if __name__ == "__main__":
    sanity()
    means = {}
    for spk in ACCENT:
        means[spk] = measure(spk)
        print(f"   measured {spk}: {sum(m['n'] for m in means[spk].values())} chart tokens")
    loo(means)
    sex_check(means)
    sessions(means)
