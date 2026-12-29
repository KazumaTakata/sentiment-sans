"""How well the font colours texts whose words were marked by Claude without seeing the font.

    .venv/bin/python -I ja/check.py [font.ttf] [-v] [--test]

bench.tsv is for finding mistakes. test.tsv (--test) only measures: its texts were never read to fix anything.
"""

import re
import sys
from pathlib import Path

import uharfbuzz as hb

HERE = Path(__file__).resolve().parent


def colours(font, text: str, features=None) -> list[int]:
    """1, -1 or 0 for every character."""
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.guess_segment_properties()
    hb.shape(font, buffer, features or {})
    out = [0] * len(text)
    for info in buffer.glyph_infos:
        if match := re.search(r"\.f([pn])\d$", font.glyph_to_string(info.codepoint)):
            out[info.cluster] = 1 if match[1] == "p" else -1
    return out


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    path = args[0] if args else HERE.parent / "build/SentimentSansJP-Regular.ttf"
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
    right = missed = wrong = extra = 0
    for line in (HERE / ("test.tsv" if "--test" in sys.argv else "bench.tsv")).read_text(encoding="utf-8").splitlines():
        text, _, marks = line.partition("\t")
        found, rest, notes = colours(font, text), [], []
        used, at = [False] * len(text), 0
        for mark in marks.split():
            word, sign = mark.rsplit(":", 1)
            sign = 1 if sign == "+" else -1
            start = text.find(word, at)
            start = text.find(word) if start < 0 else start
            at = start + len(word)
            part = found[start:at]
            used[start:at] = [True] * len(word)
            if not any(part):
                missed += 1
                notes.append(f"見落とし {word}")
            elif sum(part) * sign > 0:
                right += 1
            else:
                wrong += 1
                notes.append(f"逆 {word}")
        # Runs of colour that touch no marked word.
        for match in re.finditer(r"p+|n+", "".join("pn "[0 if c > 0 else 1 if c < 0 else 2] for c in found)):
            if not any(used[match.start() : match.end()]):
                extra += 1
                notes.append(f"余分 {text[match.start():match.end()]}")
        if notes and "-v" in sys.argv and "--test" not in sys.argv:
            print(text, "|", " / ".join(notes))
    precision, recall = right / max(1, right + wrong + extra), right / max(1, right + wrong + missed)
    print(f"語 {right + wrong + missed}: 正しい {right}, 逆 {wrong}, 見落とし {missed}, 余分 {extra}, F1 {2 * precision * recall / max(1e-9, precision + recall):.3f}")


if __name__ == "__main__":
    main()
