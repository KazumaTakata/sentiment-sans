"""Check that the network in the font (ss01) gives the same colours as the network in src/neural.json.

Run:  .venv/bin/python -I src/check_neural.py [font.ttf] [text file, one text per line]

Without a text file: random texts made of words the network knows and doesn't, in any case and with punctuation.
"""

import json
import random
import re
import sys
from pathlib import Path

import uharfbuzz as hb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build  # noqa: E402

TABLES = json.loads((ROOT / "src/neural.json").read_text())
LEXICON = build.load_lexicon(set(build.CHARACTERS))
STRENGTHS, PHRASE_STRENGTHS = build.load_strengths(LEXICON)
INTENSIFIED = re.compile(rf"(?<![A-Za-z0-9])({'|'.join(build.INTENSIFIERS)})[ \u00a0]$", re.I)
WORD = re.compile(r"(?<![A-Za-z0-9])(?<!['’])[A-Za-z]+(?:['’][A-Za-z]+)*(?![0-9])")


def by_words() -> dict[tuple[str, ...], tuple[int, int, str | None]]:
    """{words of a phrase: (place of the marked word, class, strength)}"""
    out = {}
    for phrase, c in sorted(TABLES["phrases"].items()):
        words = phrase.split(" ")
        out.setdefault(tuple(w.strip("[]") for w in words), ([w[0] == "[" for w in words].index(True), c, PHRASE_STRENGTHS.get(phrase)))
    return out


PHRASES = by_words()


def classes_of(text: str) -> list[tuple[int, str | None]]:
    """The class of each word, and its own strength, such as "p7". The longest phrase wins; its words are one space or hyphen apart."""
    text = text.lower().replace("’", "'").replace("\u00a0", " ")
    places = [m.span() for m in WORD.finditer(text)]
    words = [text[a:b] for a, b in places]
    units = TABLES["units"]
    known = [w if w in units else w.split("'")[0] for w in words]  # "film's" counts as "film"
    out = [(units.get(w, units["<other>"]), STRENGTHS.get(w) if w in units else None) for w in known]
    longest = [0] * len(words)
    for i in range(len(words)):
        for size in range(2, 7):
            if i + size > len(words) or text[places[i + size - 2][1] : places[i + size - 1][0]] not in (" ", "-"):
                break
            if found := PHRASES.get(tuple(words[i : i + size])):
                at = i + found[0]
                if size > longest[at]:
                    longest[at], out[at] = size, found[1:]
    return out


def expected(text: str) -> list[int]:
    """The level of each word according to the tables, its own strength, capitals and "!"."""
    sentences, end = [[]], 0
    for match, (c, strength) in zip(WORD.finditer(text), classes_of(text)):
        if re.search(r"[.!?]", text[end : match.start()]):
            sentences.append([])
        end = match.end()
        louder = len(re.match("!{0,2}", text[end:])[0]) + (match[0][:2].isalpha() and match[0][:2].isupper() and len(match[0]) > 1)
        louder += bool(INTENSIFIED.search(text[: match.start()]))
        sentences[-1].append((c, strength, louder))
    out = []
    for words in sentences:
        m, following = 0, []
        for c, _, _ in reversed(words):
            m = TABLES["back"][m][c]
            following.append(m)
        h = 0
        for m, (_, strength, louder) in zip(reversed(following), words):
            h = TABLES["next"][h][m]
            level = TABLES["levels"][h]
            if level == 0:
                out.append(0)
                continue
            sign, level = (1 if level > 0 else -1), abs(level)
            if strength:
                own = 1 if strength[0] == "p" else -1
                level = int(strength[1])
                level = level if own == sign else max(1, round(level * build.NEGATION_SCALE))
            out.append(sign * min(build.LEVELS, level + louder))
    return out


def in_font(font: hb.Font, text: str) -> list[list[int]]:
    """The levels of the letters of each word according to the font."""
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"calt": False, "ss01": True})
    names = [font.glyph_to_string(info.codepoint) for info in buf.glyph_infos]
    assert not any(re.fullmatch(r"mk_[a-z]|en|we|c0|[cs][pn]\d|[hmw]\d+(_[pn]\d)?", name) for name in names), "a mark is left over"
    levels = [re.search(r"\.f([pn])(\d)$", name) for name in names]
    levels = [(1 if m[1] == "p" else -1) * int(m[2]) if m else 0 for m in levels]
    return [[y for y, c in zip(levels[m.start() : m.end()], m[0]) if c.isalpha()] for m in WORD.finditer(text)]


def random_texts(count: int) -> list[str]:
    rng = random.Random(0)
    words = [u for u in TABLES["units"] if u[0] != "<"] + ["xylograph", "qwz", "zebraic", "bestx", "ungoodly"] * 200
    phrases = [" ".join(p) for p in PHRASES]
    texts = []
    for _ in range(count):
        text = ""
        for _ in range(rng.randint(1, 14)):
            word = rng.choice(phrases if rng.random() < 0.2 else words)
            word = rng.choice([word, word, word.capitalize(), word.upper(), word.replace("'", "’")])
            after = [" "] * 8 + [", ", ". ", "! ", "-", " (", "\u00a0"]
            if rng.random() < 0.05:
                word = rng.choice(build.INTENSIFIERS) + " " + word
            text += word + rng.choice(after if re.search("['’]", word) else after + ["’s "])
        texts.append(text.strip())
    return texts


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build/SentimentSans-Regular.ttf")
    font = hb.Font(hb.Face(hb.Blob.from_file_path(path)))
    texts = Path(sys.argv[2]).read_text().splitlines() if len(sys.argv) > 2 else random_texts(5000)
    wrong = []
    for text in texts:
        want, got = expected(text), in_font(font, text)
        if any(set(letters) != {level} for level, letters in zip(want, got, strict=True)):
            wrong.append((text, want, got))
    print(f"{len(texts) - len(wrong)} of {len(texts)} texts match")
    for text, want, got in wrong[:5]:
        print(f"  {text!r}\n    tables {want}\n    font   {got}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
