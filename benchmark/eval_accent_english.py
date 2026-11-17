"""python benchmark/eval_accent_english.py   (seconds; needs the means from eval_accent_db.py measure)

Accent-of-English test on the native-English speakers of the Speech Accent Archive only. Each speaker's
accent group comes from the place they grew up in (US, Australia, UK or Jamaica), not from a language label.
Leave-one-speaker-out: is the nearest other speaker in the same accent group?

Chance figures: 'random' is the expected number of hits if the nearest speaker were picked at random;
'always US' is the score of guessing the largest group every time.
"""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
for _p in (PROJ, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from syllabic import accent  # noqa: E402
import eval_accent_db as E  # noqa: E402


def group(place):
    p = place.lower()
    if "usa" in p:
        return "US"
    if "australia" in p:
        return "Australia"
    return "UK/Jamaica"


def main():
    rows = [r for r in E.load_means(15) if r["lang"] == "english"]
    for r in rows:
        r["acc"] = group(r["place"])
    print(f"native-English speakers measured: {len(rows)}")
    print("  " + ", ".join(f"{r['id']} {r['acc']}" for r in rows))
    sizes = Counter(r["acc"] for r in rows)
    print("  groups: " + ", ".join(f"{g} {n}" for g, n in sizes.most_common()))

    hits, expected = 0, 0.0
    for a in rows:
        scored = []
        for b in rows:
            if b is a:
                continue
            r = accent.compare(a["vowels"], b["vowels"], min_n=E.MIN_N_DB)
            if r:
                scored.append((r["distance"], b))
        if not scored:
            continue
        scored.sort(key=lambda x: x[0])
        nb = scored[0][1]
        same = sum(1 for _, b in scored if b["acc"] == a["acc"])
        expected += same / len(scored)
        ok = nb["acc"] == a["acc"]
        hits += ok
        print(f"  {a['id']:11s} ({a['acc']:10s}) nearest {nb['id']:11s} ({nb['acc']:10s}) "
              f"{'hit' if ok else 'miss'}")
    n = len(rows)
    print(f"\nnearest other speaker in the same accent group: {hits} of {n}")
    print(f"random matching would give about {expected:.1f} of {n}")
    print(f"always guessing US would give {sizes['US']} of {n}")


if __name__ == "__main__":
    main()
