"""Clean the raw South Park CSVs into normalized script text.

Reads  data/SouthPark_Episodes.csv, data/SouthPark_Lines.csv
Writes data/clean/episodes/sXXeYY.txt   one file per episode
       data/clean/train.txt, val.txt    episodes concatenated, split BY EPISODE
       data/clean/split.json            which episode went where (+ seed)

Format:  CARTMAN: Screw you guys, I'm going home.   (one utterance per line)
         ---                                         (scene break / episode boundary)

Run:  python src/clean.py            (add --help for options)
"""
import argparse
import collections
import csv
import json
import random
import re
import unicodedata
from pathlib import Path

# Lines-file titles that differ from the Episodes-file titles.
TITLE_ALIASES = {
    "Imaginationland": "Imaginationland Episode I",
    "REHASH": "#REHASH",
    "HappyHolograms": "#HappyHolograms",
    "Shots": "Shots!!!",
}

# Speaker variants -> canonical name (applied after stripping colons/parentheticals).
SPEAKER_ALIASES = {
    "Kyle Broflovski": "Kyle",
    "Eric Cartman": "Cartman",
    "Stan Marsh": "Stan",
    "Kenny McCormick": "Kenny",
    "Butters Stotch": "Butters",
    "Randy Marsh": "Randy",
    "Herbert Garrison": "Mr. Garrison",
    "Mr. Herbert Garrison": "Mr. Garrison",
    "Garrison": "Mr. Garrison",
}

MULTI_SPEAKER = re.compile(r"[,/&]|\band\b", re.IGNORECASE)
SCENE_HEADING = re.compile(
    r"^[^.!?]{2,80}?,\s*(?:[\w'-]+\s+){0,3}?"
    r"(day|night|morning|evening|afternoon|dawn|dusk|midday)\b",
    re.IGNORECASE,
)
PUNCT_MAP = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", " ": " ",
})


def to_ascii(text: str) -> str:
    text = text.translate(PUNCT_MAP)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return "".join(c for c in text if c == " " or 32 < ord(c) < 127)


def clean_line(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", " ", text)   # [stage directions]
    text = re.sub(r"\[.*$", " ", text)         # unbalanced "[" -> drop the rest
    text = text.replace("]", " ")
    text = to_ascii(text)
    return re.sub(r"\s+", " ", text).strip()


def canon_speaker(raw: str) -> str:
    name = re.sub(r"\([^)]*\)", "", raw).strip().rstrip(":").strip().strip('"')
    name = re.sub(r"\s+", " ", name)
    return SPEAKER_ALIASES.get(name, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--min-lines", type=int, default=100,
                    help="speakers with fewer lines (after canonicalizing) become OTHER")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    data = Path(args.data)
    out = data / "clean"
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    with open(data / "SouthPark_Episodes.csv", encoding="utf-8-sig", newline="") as f:
        episodes = list(csv.DictReader(f))
    with open(data / "SouthPark_Lines.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Group rows by episode title (resolving aliases), preserving order.
    by_title = collections.defaultdict(list)
    for r in rows:
        by_title[TITLE_ALIASES.get(r["Title"], r["Title"])].append(r)

    # Speaker counts (canonical, single-speaker rows only) to decide who is "main".
    counts = collections.Counter()
    for r in rows:
        if r["Character"] == "Scene Description" or MULTI_SPEAKER.search(r["Character"]):
            continue
        counts[canon_speaker(r["Character"])] += 1
    main_speakers = {s for s, n in counts.items() if n >= args.min_lines and s}

    stats = collections.Counter()
    episode_text = {}  # key -> text
    for ep in episodes:
        key = f"s{int(ep['Season']):02d}e{int(ep['Episode']):02d}"
        lines, last_was_break = [], True  # True: suppress leading/duplicate breaks
        for r in by_title.get(ep["Title"], []):
            who, text = r["Character"], r["Line"]
            if who == "Scene Description":
                if SCENE_HEADING.match(text.strip()) and not last_was_break:
                    lines.append("---")
                    last_was_break = True
                    stats["scene_breaks"] += 1
                else:
                    stats["scene_desc_dropped"] += 1
                continue
            if MULTI_SPEAKER.search(who):
                stats["multi_speaker_dropped"] += 1
                continue
            text = clean_line(text)
            if not text:
                stats["empty_dropped"] += 1
                continue
            name = canon_speaker(who)
            label = name.upper() if name in main_speakers else "OTHER"
            lines.append(f"{label}: {text}")
            last_was_break = False
            stats["utterances"] += 1
        while lines and lines[-1] == "---":
            lines.pop()
        episode_text[key] = "\n".join(lines) + "\n"
        (out / "episodes" / f"{key}.txt").write_text(episode_text[key], encoding="utf-8", newline="\n")

    # Split BY EPISODE (seeded) so no episode appears in both train and val.
    keys = sorted(episode_text)
    rng = random.Random(args.seed)
    val_keys = set(rng.sample(keys, max(1, round(len(keys) * args.val_frac))))
    train_keys = [k for k in keys if k not in val_keys]
    val_keys = sorted(val_keys)
    for name, ks in (("train", train_keys), ("val", val_keys)):
        text = "---\n".join(episode_text[k] for k in ks)  # episode boundary = scene break
        (out / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
    (out / "split.json").write_text(
        json.dumps({"seed": args.seed, "train": train_keys, "val": val_keys}, indent=1))

    # Report
    train = (out / "train.txt").read_text(encoding="utf-8")
    val = (out / "val.txt").read_text(encoding="utf-8")
    vocab = sorted(set(train + val))
    missing = [e["Title"] for e in episodes if e["Title"] not in by_title]
    print(f"episodes: {len(episode_text)}  (train {len(train_keys)}, val {len(val_keys)})  missing: {missing}")
    print(f"utterances: {stats['utterances']}")
    print(f"scene breaks: {stats['scene_breaks']}  |  scene descriptions dropped: {stats['scene_desc_dropped']}")
    print(f"multi-speaker dropped: {stats['multi_speaker_dropped']}  |  empty after cleaning: {stats['empty_dropped']}")
    print(f"chars: train {len(train):,}  val {len(val):,}")
    print(f"vocab size: {len(vocab)}  -> baseline ln(V) = {__import__('math').log(len(vocab)):.3f}")
    print("vocab:", "".join(vocab))
    speakers = collections.Counter(l.split(":", 1)[0] for l in (train + val).splitlines() if l != "---")
    print(f"speakers kept ({len(main_speakers)}) + OTHER:", speakers.most_common(12), "...")
    print(f"OTHER share: {speakers['OTHER'] / sum(speakers.values()):.1%}")


if __name__ == "__main__":
    main()
