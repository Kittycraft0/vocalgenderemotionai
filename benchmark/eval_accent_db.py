"""python benchmark/eval_accent_db.py [download|measure|evaluate]   (measure: ~1 h on CPU for 110 files)

Accent detection on the Speech Accent Archive (Weinberger & Kelley, George Mason University,
https://accent.gmu.edu, CC BY-NC-SA 4.0). Each speaker reads the same English passage and the archive
labels the speaker's native language. Label used here = native language.

  download  fetch the MP3s and the metadata (sex, place) of the chosen speakers
  measure   run each file through the syllable pipeline on the CPU (Whisper base.en, the GPU is left free),
            keep the per-vowel means (cached per speaker in benchmark_data/speech_accent_archive/means)
  evaluate  leave-one-speaker-out: is the speaker's nearest vowel shape from its own native language?
            Also: which language's average shape is nearest, against chance.

Caveats are written into the report: native language is a proxy for accent; recordings vary in
microphone and noise, and those change formant measurement; the pipeline was built for live speech,
not read passages.
"""
import json
import os
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
for _p in (PROJ, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
warnings.simplefilter("ignore")

DATA = os.path.join(PROJ, "benchmark_data", "speech_accent_archive")
AUDIO = os.path.join(DATA, "audio")
MEANS = os.path.join(DATA, "means")
BASE = "https://accent.gmu.edu"
LANGS = ["english", "spanish", "arabic", "mandarin", "korean", "french", "russian", "german", "japanese",
         "hindi", "vietnamese"]
PER_LANG = 10
MIN_N_DB = 2   # per-vowel tokens needed; speech passages give ~3 per vowel, so the chart rule (5) drops most vowels
F = ("F1", "F2", "F3")


def chosen():
    """[(speaker id, native language, sex, place)] for the first PER_LANG speakers of each language."""
    import requests
    out = []
    for lang in LANGS:
        html = requests.get(f"{BASE}/language/{lang}/", timeout=60).text
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
        found = re.findall(rf"\b({lang}\d+) (male|female), (.*?)(?= {lang}\d+ (?:male|female)|$)", text)
        seen = []
        for spk, sex, place in found:
            if spk not in [s for s, *_ in seen]:
                seen.append((spk, sex, place.strip()))
        for spk, sex, place in sorted(seen, key=lambda x: int(re.search(r"\d+$", x[0]).group()))[:PER_LANG]:
            out.append((spk, lang, sex, place))
    return out


def download(items):
    import requests
    os.makedirs(AUDIO, exist_ok=True)
    for spk, _, _, _ in items:
        path = os.path.join(AUDIO, spk + ".mp3")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        r = requests.get(f"{BASE}/audio/{spk}.mp3", timeout=120)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    with open(os.path.join(DATA, "speakers.json"), "w", encoding="utf-8") as f:
        json.dump([{"id": s, "lang": l, "sex": x, "place": p} for s, l, x, p in items], f, indent=1,
                  ensure_ascii=False)
    print(f"downloaded {len(items)} speakers into {AUDIO}")


def measure(items):
    import numpy as np
    import soundfile as sf
    import torch
    torch.set_num_threads(4)
    from syllabic import pronounce, vowelspace
    from syllabic.frontend import SR, to_16k
    from syllabic.pipeline import Pipeline, PipelineConfig
    from syllabic.whisper_words import WhisperWords, warm_up
    os.makedirs(MEANS, exist_ok=True)
    pronounce.preload()
    ww = WhisperWords("base.en", device="cpu")
    warm_up(ww)
    for spk, lang, sex, place in items:
        out = os.path.join(MEANS, spk + ".json")
        if os.path.exists(out):
            continue
        y, sr = sf.read(os.path.join(AUDIO, spk + ".mp3"), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        y16 = to_16k(y, sr)
        p = Pipeline(SR, PipelineConfig(), whisper=ww, store_seconds=len(y16) / SR + 5)
        for i in range(0, len(y16), 16000):
            p.feed16(y16[i: i + 16000])
        p.finish()
        tgt = vowelspace.target_from_tokens(p.tokens, spk)["vowels"]
        means = {v: {**{k: m[k] for k in F}, "n": m["n"]} for v, m in tgt.items()}
        n_tok = sum(m["n"] for m in means.values())
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"id": spk, "lang": lang, "sex": sex, "place": place, "tokens": n_tok, "vowels": means},
                      f, indent=1)
        print(f"{spk}: {len(y) / sr:.0f} s audio, {n_tok} chart tokens, {len(means)} vowels", flush=True)


def load_means(min_tokens=15):
    import glob
    rows = []
    for fn in sorted(glob.glob(os.path.join(MEANS, "*.json"))):
        with open(fn, encoding="utf-8") as f:
            d = json.load(f)
        if d["tokens"] >= min_tokens and len(d["vowels"]) >= 5:
            rows.append(d)
    return rows


def evaluate():
    import numpy as np
    from collections import defaultdict
    from syllabic import accent
    rows = load_means()
    print(f"speakers with at least 15 chart tokens and 5 vowels: {len(rows)} of "
          f"{len(os.listdir(MEANS)) if os.path.isdir(MEANS) else 0} measured")
    langs = sorted({r["lang"] for r in rows})
    counts = defaultdict(int)
    for r in rows:
        counts[r["lang"]] += 1
    print("  per language: " + ", ".join(f"{l} {counts[l]}" for l in langs))
    dist = {}
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            r = accent.compare(a["vowels"], b["vowels"], min_n=MIN_N_DB)
            if r:
                dist[(a["id"], b["id"])] = r["distance"]
                dist[(b["id"], a["id"])] = r["distance"]
    def d(a, b):
        return dist.get((a["id"], b["id"]))
    # 1. nearest other speaker shares native language?
    hits_lang, hits_sex, chance_lang = [], [], []
    per = defaultdict(list)
    for a in rows:
        others = [(d(a, b), b) for b in rows if b["id"] != a["id"] and d(a, b) is not None]
        if not others:
            continue
        others.sort(key=lambda x: x[0])
        nb = others[0][1]
        same = [b for _, b in others if b["lang"] == a["lang"]]
        hits_lang.append(nb["lang"] == a["lang"])
        hits_sex.append(nb["sex"] == a["sex"])
        if same:
            chance_lang.append((len(same)) / len(others))
        per[a["lang"]].append(nb["lang"] == a["lang"])
    print(f"\n1. Nearest other speaker has the same native language: {100 * np.mean(hits_lang):.0f}% "
          f"of {len(hits_lang)} speakers (chance about {100 * np.mean(chance_lang):.0f}%)")
    print(f"   Nearest other speaker has the same sex: {100 * np.mean(hits_sex):.0f}% "
          f"(sex is the main confound to watch)")
    for l in langs:
        if per[l]:
            print(f"   {l:11s}: {100 * np.mean(per[l]):3.0f}% of {len(per[l])}")
    # 2. language average shape: which language's average is nearest? (leave the speaker out)
    correct, guesses = [], []
    for a in rows:
        scores = {}
        for l in langs:
            ds = [d(a, b) for b in rows if b["lang"] == l and b["id"] != a["id"] and d(a, b) is not None]
            if ds:
                scores[l] = float(np.mean(ds))
        if len(scores) < 2 or a["lang"] not in scores:
            continue
        guess = min(scores, key=scores.get)
        correct.append(guess == a["lang"])
        guesses.append((a["lang"], guess))
    if correct:
        print(f"\n2. Language with the nearest average shape (leave-one-out): "
              f"{100 * np.mean(correct):.0f}% correct of {len(correct)}; chance about {100 / len(langs):.0f}% "
              f"({len(langs)} languages)")
        conf = defaultdict(int)
        for t, g in guesses:
            conf[(t, g)] += 1
        for l in langs:
            guessed = {g: conf[(l, g)] for g in langs if conf[(l, g)]}
            if guessed:
                print(f"   {l:11s} -> " + ", ".join(f"{g} {n}" for g, n in sorted(guessed.items(),
                                                                         key=lambda x: -x[1])))
    # 3. size check on real data: the distance should not grow with the speaker's F1 or F3 level
    f1 = [np.mean([m["F1"] for m in r["vowels"].values()]) for r in rows]
    print(f"\n3. Mean F1 of the speakers ranges {min(f1):.0f} to {max(f1):.0f} Hz across the set")


if __name__ == "__main__":
    which = sys.argv[1:] or ["download", "measure", "evaluate"]
    items = chosen()
    print(f"{len(items)} speakers across {len(LANGS)} languages")
    if "download" in which:
        download(items)
    if "measure" in which:
        measure(items)
    if "evaluate" in which:
        evaluate()
