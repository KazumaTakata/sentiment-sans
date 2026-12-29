"""Shape sample sentences with HarfBuzz and show each character's colour state.

Run:  .venv/bin/python -I src/check_shaping.py [font.ttf]

Each character is shown as  char:state  where state is
  .      plain
  fp3    flat positive 3       fn3  flat negative 3
  dp3    fading after a word    up3  leading into a word
"""

import sys
import time
from pathlib import Path

import uharfbuzz as hb

ROOT = Path(__file__).resolve().parent.parent
FONT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/SentimentSans-Regular.ttf"

SAMPLES = [
    "I love this.",
    "Good morning",
    "GOOD news",
    "goodness me",
    "this is not good",
    "this isn't bad",
    "this is very good",
    "not very good",
    "Not good at all",
    "a terrible, horrible day",
    "nice :)",
    "I don't like it",
    "I don't\u00a0hate it",
    "this is GOOD",
    "this is good!",
    "this is good!!",
    "not good!",
    "AMAZING!!",
]


def states(font: hb.Font, text: str) -> list[str]:
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {})
    names = [font.glyph_to_string(info.codepoint) for info in buf.glyph_infos]
    out = []
    for name in names:
        suffix = name.rsplit(".", 1)[1] if "." in name else ""
        out.append(suffix if suffix[:1] in ("f", "d", "u") and suffix[1:2] in ("p", "n") else ".")
    return out


def main() -> None:
    blob = hb.Blob.from_file_path(str(FONT))
    font = hb.Font(hb.Face(blob))
    for text in SAMPLES:
        marks = states(font, text)
        print(f"{text!r}")
        print("   " + " ".join(f"{c}:{s}" for c, s in zip(text, marks)))

    paragraph = ("The concert was absolutely wonderful, but the queue was awful and I was not happy. " * 40).strip()
    start = time.perf_counter()
    for _ in range(20):
        states(font, paragraph)
    per_run = (time.perf_counter() - start) / 20 * 1000
    print(f"\nshaping {len(paragraph)} characters: {per_run:.1f} ms")


if __name__ == "__main__":
    main()
