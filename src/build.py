"""Sentiment Sans: a font that colours English words by sentiment, with a glow that fades out around them.

Build:  .venv/bin/python -I src/build.py

Every character in CHARACTERS gets stand-ins that differ only in colour (COLRv1):
  a.fp3   flat:  the whole glyph in positive colour 3
  a.dp3   down:  a gradient from positive 3 on the left to positive 2 on the right
  a.up3   up:    a gradient from positive 2 on the left to positive 3 on the right
and the same with n for negative.

The words themselves get the plain positive or negative colour. Their level is how far the glow reaches: it only
mixes with the text colour (CSS color) in the last few letters. So the palette holds two colours, 0 positive and
1 negative, and CSS can override them.

The calt feature runs these lookups, in this order:
  tokens_*  emoticons and words with a hyphen in the lexicon become flat at their level
  mark_*    every other word gets an empty mark before it and one after it: good -> mk_g g o o d we
  lexicon_* the mark before a word in the lexicon takes the colour of the word
  paint     the letters take the colour of the mark before them, and the marks go away
  exclaim   "good!" is one level stronger, "good!!" two, right to left (rsub)
  shout     "GOOD" is one level stronger
  boost     "very good" is one level stronger than "good"
  negate    "not good" flips sign and gets weaker
  fade      the glyphs after a word step down one level each, left to right
  lead_in   the glyphs before a word step up to it, right to left (rsub)

The ss01 feature colours by a small recurrent neural network instead (src/train.py, src/neural.json), which reads the
text in both directions. The network is a few tables, and each is a lookup. The states are on glyphs of their own,
without width, so that the letters need no glyph per state:
  mark_*   as in calt
  phrases_* a word in a phrase that changes its feeling -> class, on the mark before it: w<class>
  units_*  every other word -> class. For a word in the lexicon also how strong it is by itself: w<class>_p7
  apart    w<class>_p7 -> two marks, w<class> and sp7. The next lookups skip sp7
  back     right to left (rsub). (state of the next word, class) -> state m. Only the marks count, letters are skipped
  step     left to right. (state h of the word before, m) -> state h
  level    state -> colour, on the mark
  strength the sign is from the network, the level from sp7. A word that is turned gets weaker
  paint    the letters take the colour of the mark before them, and the marks go away
Then exclaim, shout, boost, fade and lead_in, as in calt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent

ROOT = Path(__file__).resolve().parent.parent
LEXICON = ROOT / "vendor/vader/vader_lexicon.txt"
RATINGS = ROOT / "src/ratings.json"
NEURAL = ROOT / "src/neural.json"
PHRASES = ROOT / "src/phrases.tsv"
OUT_DIR = ROOT / "build"
DEMO = ROOT / "demo"

FAMILY = "Sentiment Sans"
# Each is built from vendor/geist/Geist-<weight>.ttf.
WEIGHTS = ["Regular", "Medium", "SemiBold", "Bold"]
LEVELS = 8
RULES_PER_LOOKUP = 1000  # many more overflow the 16-bit offsets in GSUB
SIGNS = ("p", "n")

# Words whose VADER mean is weaker than this stay uncoloured.
MIN_WORD_SCORE = 0.9
# Emoticons are noisier, so they need a stronger score.
MIN_EMOTICON_SCORE = 1.5
# VADER scales a negated word by -0.74.
NEGATION_SCALE = 0.74

NEGATORS = ["not", "no", "never", "n't", "n’t"]
INTENSIFIERS = ["very", "so", "really", "extremely", "totally", "absolutely", "incredibly", "truly", "super"]

CHARACTERS = [chr(c) for c in range(0x20, 0x7F)] + list("‘’“”–—…")
# A mark per first letter: a shaper tries every rule that starts with the glyph at hand, so this leaves few of them.
WORD_MARKS = [f"mk_{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
STRENGTH_MARKS = [f"s{sign}{level}" for sign in "pn" for level in range(1, 9)]
SKIPPED_MARKS = ["we", *STRENGTH_MARKS]
WORD_CHARACTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

# The two colours at full strength: for light backgrounds, and for dark ones. Contrast with the page is at least 4.5:1.
PALETTES = {
    "light": {"p": "#00863a", "n": "#e0202f"},
    "dark": {"p": "#4ade80", "n": "#ff7070"},
}
# How much of the colour is left at the last levels of the glow; the rest is the text colour. Above them, all of it.
# Few and steep, because a colour half mixed with dark text is dull.
GLOW_TAIL = {0: 0.0, 1: 0.45, 2: 0.75, 3: 0.9}
LIGHT_BACKGROUND = 1
DARK_BACKGROUND = 2
FOREGROUND = 0xFFFF


# ---------- colour ----------


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))


def strength(level: int) -> float:
    """How much of the positive or negative colour the glow has at this level, 0 to 1."""
    return GLOW_TAIL.get(level, 1.0)


def colrv0_palette() -> list[tuple[str, float]]:
    """(sign, opacity) of each palette entry in the COLRv0 fonts, which can only fade through the palette.

    0 and 1 are the full colours, as in the COLRv1 palette. Then the tail of the glow: positive 3 to 1 (2-4)
    and negative 3 to 1 (5-7).
    """
    tail = sorted((s for s in GLOW_TAIL.values() if s > 0), reverse=True)
    return [(sign, 1.0) for sign in SIGNS] + [(sign, s) for sign in SIGNS for s in tail]


# ---------- glyphs ----------


def variant(glyph: str, kind: str, sign: str, level: int) -> str:
    return f"{glyph}.{kind}{sign}{level}"


def add_variant_glyphs(font: TTFont, bases: list[str]) -> list[tuple[str, str]]:
    """Each variant is a composite of its base, so it costs a few bytes and still draws without COLR."""
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    added = []
    for base in bases:
        for kind in ("f", "d", "u"):
            for sign in SIGNS:
                for level in range(1, LEVELS + 1):
                    name = variant(base, kind, sign, level)
                    glyph = Glyph()
                    if glyf[base].numberOfContours == 0:
                        glyph.numberOfContours = 0
                    else:
                        component = GlyphComponent()
                        component.glyphName = base
                        component.x = 0
                        component.y = 0
                        component.flags = 0x0200 | 0x0004  # USE_MY_METRICS | ROUND_XY_TO_GRID
                        glyph.numberOfContours = -1
                        glyph.components = [component]
                    glyf[name] = glyph
                    hmtx[name] = hmtx[base]
                    added.append((name, base))
    font.setGlyphOrder(list(glyf.glyphOrder))
    return added


def mark_names(tables: dict) -> list[str]:
    """mk_<letter>: a word, not classified yet. en: the end of a sentence, where both directions start afresh. c: a colour.

    There are also glyphs that the network skips: we, the end of a word, and sp7, a word that is positive by itself, level 7.
    """
    names = [*WORD_MARKS, "en"] + [f"w{i}" for i in range(len(tables["back"][0]))]
    names += combined_marks(tables)
    names += [f"m{i}" for i in range(len(tables["back"]))] + [f"h{i}" for i in range(len(tables["next"]))]
    return names + [colour_mark(level) for level in range(-LEVELS, LEVELS + 1)]


def combined_marks(tables: dict) -> list[str]:
    """w3_p7: class 3 and strength p7 on one glyph, for a word or a phrase."""
    words, phrases = load_strengths(load_lexicon(set(CHARACTERS)))
    pairs = {(tables["units"][w], strength) for w, strength in words.items() if w in tables["units"]}
    pairs |= {(c, phrases[phrase]) for phrase, c in tables["phrases"].items() if phrase in phrases}
    return [f"w{c}_{strength}" for c, strength in sorted(pairs)]


def colour_mark(level: int) -> str:
    return "c0" if level == 0 else f"c{'p' if level > 0 else 'n'}{abs(level)}"


def add_marks(font: TTFont, tables: dict) -> None:
    """Empty glyphs that only exist while shaping. GDEF tells them from letters, so that lookups can skip letters."""
    class_defs = font["GDEF"].table.GlyphClassDef.classDefs
    for name in font.getGlyphOrder():
        class_defs.setdefault(name, 1)
    for name in [*mark_names(tables), *SKIPPED_MARKS]:
        glyph = Glyph()
        glyph.numberOfContours = 0
        font["glyf"][name] = glyph
        font["hmtx"][name] = (0, 0)
        class_defs[name] = 2 if name in SKIPPED_MARKS else 3
    font.setGlyphOrder(list(font["glyf"].glyphOrder))


def colour_paint(font: TTFont, name: str, base: str):
    kind, sign, level = name.rsplit(".", 1)[1][0], name.rsplit(".", 1)[1][1], int(name.rsplit(".", 1)[1][2:])
    colour = SIGNS.index(sign)
    left, right = {
        "f": (1.0, 1.0),
        "d": (strength(level), strength(level - 1)),
        "u": (strength(level - 1), strength(level)),
    }[kind]
    if left == right:
        fill = {"Format": ot.PaintFormat.PaintSolid, "PaletteIndex": colour, "Alpha": 1.0}
    else:
        # The line runs from all colour to all text colour, past the edges of the glyph where needed,
        # so that the glyph itself shows the part from left to right.
        per_unit = font["hmtx"][base][0] / (left - right)
        full, none = round((left - 1) * per_unit), round(left * per_unit)
        fill = {
            "Format": ot.PaintFormat.PaintLinearGradient,
            "ColorLine": {
                "Extend": "pad",
                "ColorStop": [
                    {"StopOffset": 0.0, "PaletteIndex": colour, "Alpha": 1.0},
                    {"StopOffset": 1.0, "PaletteIndex": FOREGROUND, "Alpha": 1.0},
                ],
            },
            "x0": full,
            "y0": 0,
            "x1": none,
            "y1": 0,
            "x2": full,
            "y2": 1000,
        }
    return {"Format": ot.PaintFormat.PaintGlyph, "Glyph": base, "Paint": fill}


def colrv0_layers(font: TTFont, added: list[tuple[str, str]]) -> dict:
    """The COLRv0 version of every coloured glyph: the stronger end of its gradient.

    Safari (CoreText) can't draw COLRv1. Given a COLRv1 table it fills the solid glyphs as boxes and leaves
    the gradient glyphs empty, even when the same glyphs also have v0 records. So Safari gets a separate
    font with a v0 table only, chosen in CSS with tech(color-COLRv1).
    """
    palette = colrv0_palette()
    layers = {}
    for name, base in added:
        if font["glyf"][base].numberOfContours == 0:
            continue
        kind, sign, level = name.rsplit(".", 1)[1][0], name.rsplit(".", 1)[1][1], int(name.rsplit(".", 1)[1][2:])
        share = 1.0 if kind == "f" else strength(level)
        colour = (base, palette.index((sign, share)))
        layers[name] = [colour] if share == 1 else [(base, FOREGROUND), colour]
    return layers


def add_colour_tables(font: TTFont, added: list[tuple[str, str]]) -> None:
    paints = {}
    for name, base in added:
        if font["glyf"][base].numberOfContours == 0:
            continue
        paints[name] = colour_paint(font, name, base)
    font["COLR"] = buildCOLR(paints, version=1, glyphMap=font.getReverseGlyphMap())
    font["CPAL"] = build_palettes([(sign, 1.0) for sign in SIGNS])


def build_palettes(entries: list[tuple[str, float]]):
    """CPAL with a light and a dark palette, each with one colour per (sign, opacity)."""
    palettes = [[(*hex_to_rgb(palette[sign]), opacity) for sign, opacity in entries] for palette in PALETTES.values()]
    return buildCPAL(palettes, paletteTypes=[LIGHT_BACKGROUND, DARK_BACKGROUND])


# ---------- kerning ----------


def extend_kerning(font: TTFont, variants_of: dict[str, list[str]]) -> None:
    """Give every variant the kerning of its base, so coloured and plain text space the same."""
    gpos = font["GPOS"].table
    for lookup in gpos.LookupList.Lookup:
        for subtable in lookup.SubTable:
            if lookup.LookupType == 9:
                subtable = subtable.ExtSubTable
            if subtable.LookupType != 2:
                continue
            if subtable.Format == 1:
                old_coverage = list(subtable.Coverage.glyphs)
                pair_sets = dict(zip(old_coverage, subtable.PairSet))
                for pair_set in subtable.PairSet:
                    extra = []
                    for record in pair_set.PairValueRecord:
                        for name in variants_of.get(record.SecondGlyph, []):
                            copy = ot.PairValueRecord()
                            copy.SecondGlyph = name
                            copy.Value1 = record.Value1
                            copy.Value2 = getattr(record, "Value2", None)
                            extra.append(copy)
                    pair_set.PairValueRecord.extend(extra)
                    pair_set.PairValueCount = len(pair_set.PairValueRecord)
                for glyph in old_coverage:
                    for name in variants_of.get(glyph, []):
                        pair_sets[name] = pair_sets[glyph]
                order = font.getReverseGlyphMap()
                covered = sorted(pair_sets, key=order.__getitem__)
                subtable.Coverage.glyphs = covered
                subtable.PairSet = [pair_sets[g] for g in covered]
                subtable.PairSetCount = len(covered)
            elif subtable.Format == 2:
                covered = set(subtable.Coverage.glyphs)
                for glyph in list(covered):
                    covered.update(variants_of.get(glyph, []))
                order = font.getReverseGlyphMap()
                subtable.Coverage.glyphs = sorted(covered, key=order.__getitem__)
                for class_def in (subtable.ClassDef1, subtable.ClassDef2):
                    for glyph, cls in list(class_def.classDefs.items()):
                        for name in variants_of.get(glyph, []):
                            class_def.classDefs[name] = cls


def extend_gdef(font: TTFont, added: list[tuple[str, str]]) -> None:
    class_defs = font["GDEF"].table.GlyphClassDef.classDefs
    for name, base in added:
        class_defs[name] = class_defs.get(base, 1)


# ---------- lexicon ----------


def level_for(score: float) -> int:
    return max(1, min(LEVELS, round(abs(score) * 2)))


def load_strengths(lexicon) -> tuple[dict[str, str], dict[str, str]]:
    """({word: "p7"}, {phrase: "p7"}): how strong they are by themselves."""
    phrases = {}
    for line in PHRASES.read_text(encoding="utf-8").splitlines():
        phrase, score = line.split("\t")
        if int(score):
            phrases[phrase] = f"{'p' if int(score) > 0 else 'n'}{level_for(0.5 + abs(int(score)))}"
    return {word: f"{sign}{level}" for word, sign, level in lexicon}, phrases


def load_lexicon(characters: set[str]) -> list[tuple[str, str, int]]:
    """(token, sign, level) for every usable lexicon entry. Tokens are lower case; rules match any case."""
    entries = {}
    # Claude rated the common words of reviews, 1 to 3, and VADER adds the rest and the emoticons. Words whose sign
    # depends on the text around them are left out.
    rated = json.loads(RATINGS.read_text())
    rated["seen"] = set(rated["seen"])
    ours = {w: (0.5 + abs(v)) * (1 if v > 0 else -1) for w, v in rated["scores"].items()}
    leave_out = set(rated["contextual"]) | set(NEGATORS)
    for line in LEXICON.read_text(encoding="utf-8").splitlines():
        token, mean = line.split("\t")[:2]
        score = float(mean)
        if not all(c in characters for c in token):
            continue
        is_word = all(c.isalpha() or c in "'-" for c in token) and token[0].isalpha()
        threshold = MIN_WORD_SCORE if is_word else MIN_EMOTICON_SCORE
        if abs(score) < threshold or len(token) < 2:
            continue
        key = token.lower() if is_word else token
        if is_word and (key in rated["seen"] or key in leave_out):
            continue
        entries[key] = ("p" if score > 0 else "n", level_for(score))
    for word, score in ours.items():
        if word not in leave_out and all(c in characters for c in word):
            entries[word] = ("p" if score > 0 else "n", level_for(score))
    return [(token, sign, level) for token, (sign, level) in entries.items()]


# ---------- rules ----------


class Rules:
    def __init__(self, font: TTFont, bases_by_char: dict[str, str]):
        self.font = font
        self.base = bases_by_char
        self.bases = list(dict.fromkeys(bases_by_char.values()))

    def cls(self, glyphs) -> str:
        return "[" + " ".join(glyphs) + "]"

    def all_forms(self, base: str) -> list[str]:
        return [base] + [variant(base, k, s, l) for k in "fdu" for s in SIGNS for l in range(1, LEVELS + 1)]

    def any_case(self, char: str, coloured: bool) -> str:
        """A character in either case (and either apostrophe); with coloured, also any of its colour variants."""
        if char in "'’":
            chars = "'’"
        elif char.isalpha():
            chars = char.lower() + char.upper()
        else:
            chars = char
        glyphs = []
        for c in dict.fromkeys(chars):
            base = self.base[c]
            glyphs.extend(self.all_forms(base) if coloured else [base])
        return self.cls(glyphs)

    def word_glyphs(self, coloured: bool) -> str:
        glyphs = []
        for c in sorted(WORD_CHARACTERS):
            glyphs.extend(self.all_forms(self.base[c]) if coloured else [self.base[c]])
        return self.cls(glyphs)

    def kind(self, kind: str, sign: str, level: int) -> list[str]:
        return [variant(b, kind, sign, level) for b in self.bases]

    def mark_lookups(self) -> tuple[str, list[tuple[str, str]]]:
        """(helper lookups, lookups) that put a mark before and after every word."""
        by_letter = [(c, self.base[c]) for c in sorted(WORD_CHARACTERS) if c.isalpha()]
        letters = [g for _, g in by_letter]
        word_glyphs = [self.base[c] for c in sorted(WORD_CHARACTERS)]
        apostrophes = self.cls(self.base[c] for c in "'’")
        inside, word = self.cls(word_glyphs + [self.base[c] for c in "'’"]), self.cls(word_glyphs)
        helpers = [
            "lookup add_mark {\n" + "\n".join(f"sub {g} by mk_{c.lower()} {g};" for c, g in by_letter) + "\n} add_mark;",
            "lookup add_end {\n" + "\n".join(f"sub {g} by {g} we;" for g in word_glyphs) + "\n} add_end;",
        ]
        ends = [f"sub {self.base[c]} by en {self.base[c]};" for c in ".!?"]
        starts = [f"ignore sub {inside} {self.cls(letters)}';", f"sub {self.cls(letters)}' lookup add_mark;"]
        stops = [f"ignore sub {word}' {word};", f"ignore sub {word}' {apostrophes} {self.cls(letters)};"]
        stops.append(f"sub {word}' lookup add_end;")
        lookups = [("mark_sentences", "\n".join(ends)), ("mark_starts", "\n".join(starts)), ("mark_stops", "\n".join(stops))]
        return "\n".join(helpers), lookups

    def spell(self, word: str) -> str:
        return " ".join(self.any_case(char, coloured=False) for char in word)

    def by_word(self, name: str, targets: dict[str, str]) -> list[tuple[str, str]]:
        """Lookups that turn the mark before each word into something else, by calling the named lookup.

        No word is the beginning of another here, because of the mark at the end. And every rule is made of the same
        few classes ([a A], [b B], ...), so fontTools can write them in the small class-based format.
        """
        whole = [f"sub mk_{word[0]}' lookup {to} {self.spell(word)} we;" for word, to in sorted(targets.items())]
        # "film's" counts as "film", unless it is known itself.
        apostrophe = self.any_case("'", coloured=False)
        begun = [f"sub mk_{w[0]}' lookup {to} {self.spell(w)} {apostrophe};" for w, to in sorted(targets.items()) if "'" not in w]
        chunks = [rules[i : i + RULES_PER_LOOKUP] for rules in (whole, begun) for i in range(0, len(rules), RULES_PER_LOOKUP)]
        return [(f"{name}_{i}", "\n".join(chunk)) for i, chunk in enumerate(chunks)]

    def paint(self) -> list[tuple[str, str]]:
        letters = [self.base[c] for c in sorted(WORD_CHARACTERS) if c.isalpha()]
        inner = [self.base[c] for c in sorted(WORD_CHARACTERS)] + [self.base[c] for c in "'’"]
        levels = [level for level in range(-LEVELS, LEVELS + 1) if level]
        flat = lambda glyphs, v: self.cls(variant(g, "f", "p" if v > 0 else "n", abs(v)) for g in glyphs)  # noqa: E731
        lines = [f"sub {colour_mark(v)} {self.cls(letters)}' by {flat(letters, v)};" for v in levels]
        lines += [f"sub {flat(inner, v)} {self.cls(inner)}' by {flat(inner, v)};" for v in levels]
        gone = [*WORD_MARKS, "en", "we", *(colour_mark(v) for v in range(-LEVELS, LEVELS + 1))]
        return [("paint", "\n".join(lines)), ("unmark", "\n".join(f"sub {g} by NULL;" for g in gone))]

    def lexicon_lookups(self, lexicon) -> list[tuple[str, str]]:
        is_word = lambda token: all(c.isalpha() or c == "'" for c in token)  # noqa: E731
        tokens = [e for e in lexicon if not is_word(e[0])]
        colours = {t: f"to_{colour_mark(l if s == 'p' else -l)}" for t, s, l in lexicon if is_word(t)}
        marks = self.mark_lookups()[1]
        return [("tokens", self.words(tokens)), *marks, *self.by_word("lexicon", colours), *self.paint()]

    def words(self, lexicon) -> str:
        word = self.word_glyphs(coloured=False)
        lines = []
        for token, sign, level in sorted(lexicon, key=lambda e: (-len(e[0]), e[0])):
            letters = [self.any_case(c, coloured=False) for c in token]
            marked = " ".join(f"{g}'" for g in letters)
            if token[0] in WORD_CHARACTERS:
                lines.append(f"ignore sub {word} {marked};")
            if token[-1] in WORD_CHARACTERS:
                lines.append(f"ignore sub {marked} {word};")
            lines.append("sub " + " ".join(f"{g}' lookup to_f{sign}{level}" for g in letters) + ";")
        return "\n".join(lines)

    def shout(self) -> str:
        """VADER: a word in capitals is stronger. A coloured word whose first two letters are capitals goes one level up.

        Not a rule per word: a rule that matches only "G" next to the rules that match "[g G]" keeps fontTools
        from sharing class definitions, and GSUB overflows. "Good" at the start of a sentence stays as it is.
        """
        flat = {s: [g for l in range(1, LEVELS + 1) for g in self.kind("f", s, l)] for s in SIGNS}
        capitals = [self.base[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        lines = []
        # The rest of the word follows its first letter. First, so that "ignore" below doesn't stop it.
        for sign in SIGNS:
            for level in range(1, LEVELS):
                before = self.cls(self.kind("f", sign, level + 1))
                lines.append(
                    f"sub {before} {self.cls(self.kind('f', sign, level))}' by {self.cls(self.kind('f', sign, level + 1))};"
                )
        for sign in SIGNS:
            any_capital = self.cls([variant(c, "f", sign, l) for l in range(1, LEVELS + 1) for c in capitals])
            for level in range(1, LEVELS):
                first = self.cls([variant(c, "f", sign, level) for c in capitals])
                stronger = self.cls([variant(c, "f", sign, level + 1) for c in capitals])
                lines.append(f"ignore sub {self.cls(flat['p'] + flat['n'])} {first}';")
                lines.append(f"sub {first}' {any_capital} by {stronger};")
        return "\n".join(lines)

    def exclaim(self) -> str:
        """VADER: "!" makes it stronger. "good!" is one level up, "good!!" two. Runs right to left (rsub)."""
        bang = self.base["!"]
        lines = []
        for marks in (2, 1):
            for sign in SIGNS:
                weaker = [g for l in range(1, LEVELS + 1) for g in self.kind("f", sign, l)]
                stronger = [g for l in range(1, LEVELS + 1) for g in self.kind("f", sign, min(LEVELS, l + marks))]
                lines.append(f"rsub {self.cls(weaker)}' {' '.join([bang] * marks)} by {self.cls(stronger)};")
        # The rest of the word follows its last letter: a glyph weaker than the one after it catches up.
        for step in (2, 1):
            for sign in SIGNS:
                for level in range(1, LEVELS + 1 - step):
                    after = self.cls(self.kind("f", sign, level + step))
                    lines.append(
                        f"rsub {self.cls(self.kind('f', sign, level))}' {after} by {self.cls(self.kind('f', sign, level + step))};"
                    )
        return "\n".join(lines)

    def phrase(self, text: str) -> str:
        """Context glyphs for a word that may already be coloured, e.g. "no" or "super" are in the lexicon."""
        return " ".join(self.any_case(c, coloured=True) for c in text)

    def boost(self) -> str:
        word = self.word_glyphs(coloured=True)
        lines = []
        for intensifier in INTENSIFIERS:
            context = self.phrase(intensifier + " ")
            for sign in SIGNS:
                weaker = [g for l in range(1, LEVELS) for g in self.kind("f", sign, l)]
                stronger = [g for l in range(2, LEVELS + 1) for g in self.kind("f", sign, l)]
                lines.append(f"ignore sub {word} {context} {self.cls(weaker)}';")
                lines.append(f"sub {context} {self.cls(weaker)}' by {self.cls(stronger)};")
        # The rest of the word follows its first letter: a glyph one level weaker than the one before it catches up.
        for sign in SIGNS:
            for level in range(1, LEVELS):
                before = self.cls(self.kind("f", sign, level + 1))
                lines.append(
                    f"sub {before} {self.cls(self.kind('f', sign, level))}' by {self.cls(self.kind('f', sign, level + 1))};"
                )
        return "\n".join(lines)

    def negate(self) -> str:
        word = self.word_glyphs(coloured=True)
        flipped = {s: "n" if s == "p" else "p" for s in SIGNS}
        all_flat = {s: [g for l in range(1, LEVELS + 1) for g in self.kind("f", s, l)] for s in SIGNS}
        lines = []
        contexts = [n + " " + i + " " for n in NEGATORS for i in INTENSIFIERS] + [n + " " for n in NEGATORS]
        for text in contexts:
            context = self.phrase(text)
            for sign in SIGNS:
                target = [
                    variant(b, "f", flipped[sign], max(1, round(l * NEGATION_SCALE)))
                    for l in range(1, LEVELS + 1)
                    for b in self.bases
                ]
                # "n't" is the end of a word ("don't"), so only the whole-word negators need a word boundary.
                if text[0] in WORD_CHARACTERS and not text.startswith(("n't", "n’t")):
                    lines.append(f"ignore sub {word} {context} {self.cls(all_flat[sign])}';")
                lines.append(f"sub {context} {self.cls(all_flat[sign])}' by {self.cls(target)};")
        # The rest of the word follows its first letter: a glyph of the other sign right after a flipped one flips too.
        for sign in SIGNS:
            target = [
                variant(b, "f", flipped[sign], max(1, round(l * NEGATION_SCALE)))
                for l in range(1, LEVELS + 1)
                for b in self.bases
            ]
            lines.append(f"sub {self.cls(all_flat[flipped[sign]])} {self.cls(all_flat[sign])}' by {self.cls(target)};")
        return "\n".join(lines)

    def fade(self) -> str:
        lines = []
        for sign in SIGNS:
            for level in range(1, LEVELS + 1):
                before = self.kind("f", sign, level)
                if level < LEVELS:
                    before += self.kind("d", sign, level + 1)
                lines.append(
                    f"sub {self.cls(before)} {self.cls(self.bases)}' by {self.cls(self.kind('d', sign, level))};"
                )
        return "\n".join(lines)

    def lead_in(self) -> str:
        lines = []
        for sign in SIGNS:
            for level in range(1, LEVELS + 1):
                after = self.kind("f", sign, level)
                if level < LEVELS:
                    after += self.kind("u", sign, level + 1)
                lines.append(
                    f"rsub {self.cls(self.bases)}' {self.cls(after)} by {self.cls(self.kind('u', sign, level))};"
                )
        return "\n".join(lines)

    def neural(self, tables: dict, lexicon) -> tuple[str, list[tuple[str, str]]]:
        """The network as (helper lookups, lookups)."""
        back, following, levels = tables["back"], tables["next"], tables["levels"]
        classes, back_states, states = range(len(back[0])), range(len(back)), range(len(following))
        w, m = self.cls(f"w{c}" for c in classes), self.cls(f"m{i}" for i in back_states)
        other = tables["units"]["<other>"]

        strengths, phrase_strengths = load_strengths(lexicon)
        mark = lambda c, strength: f"w{c}_{strength}" if strength else f"w{c}"  # noqa: E731
        combined = combined_marks(tables)
        from_word = [*(f"w{c}" for c in classes), *combined]
        helpers = [f"lookup to_{to} {{ sub {self.cls(WORD_MARKS)} by {to}; }} to_{to};" for to in from_word]
        # From m to h, for each state of the word before.
        helpers += [
            f"lookup step_{s} {{ " + " ".join(f"sub m{i} by h{t};" for i, t in enumerate(following[s])) + f" }} step_{s};"
            for s in states
        ]
        spaces = self.cls(self.base[c] for c in " -")
        any_mark = self.cls([*WORD_MARKS, *from_word])
        phrases = []
        for phrase, c in sorted(tables["phrases"].items(), key=lambda e: (-len(e[0].split(" ")), e[0])):
            parts = [f"{any_mark} {self.spell(word)} we" for word in phrase.replace("[", "").replace("]", "").split(" ")]
            place = [word.startswith("[") for word in phrase.split(" ")].index(True)
            word = phrase.split(" ")[place].strip("[]")
            parts[place] = f"mk_{word[0]}' lookup to_{mark(c, phrase_strengths.get(phrase))} {self.spell(word)} we"
            phrases.append("sub " + f" {spaces} ".join(parts) + ";")
        chunks = [phrases[i : i + RULES_PER_LOOKUP] for i in range(0, len(phrases), RULES_PER_LOOKUP)]
        units = {word: f"to_{mark(c, strengths.get(word))}" for word, c in tables["units"].items() if not word.startswith("<")}
        strong = []
        for sign, own in ((s, o) for s in SIGNS for o in SIGNS):
            guesses = self.cls(sorted({colour_mark(v) for v in levels if v and (v > 0) == (sign == "p")}))
            for level in range(1, LEVELS + 1):
                there = level if sign == own else max(1, round(level * NEGATION_SCALE))
                strong.append(f"sub {guesses}' s{own}{level} by {colour_mark(there if sign == 'p' else -there)};")
        only_marks = "lookupflag IgnoreBaseGlyphs IgnoreLigatures;\n"
        right = [f"rsub {w}' m{s} by {self.cls(f'm{t}' for t in back[s])};" for s in back_states]
        right.append(f"rsub {w}' by {self.cls(f'm{t}' for t in back[0])};")
        left = [f"sub h{s} {m}' lookup step_{s};" for s in states] + [f"sub {m}' lookup step_0;"]
        lookups = [
            *self.mark_lookups()[1],
            *((f"phrases_{i}", "\n".join(chunk)) for i, chunk in enumerate(chunks)),
            *self.by_word("units", units),
            ("apart", "\n".join(f"sub {g} by {g.replace('_', ' s')};" for g in combined)),
            ("units_other", f"sub {self.cls(WORD_MARKS)} by w{other};"),
            ("back", only_marks + "\n".join(right)),
            ("step", only_marks + "\n".join(left)),
            ("level", "\n".join(f"sub h{s} by {colour_mark(levels[s])};" for s in states)),
            ("strength", "\n".join(strong)),
            ("strength_done", "\n".join(f"sub {g} by NULL;" for g in STRENGTH_MARKS)),
            *self.paint(),
        ]
        return "\n".join(helpers), lookups

    @staticmethod
    def in_order(words, neural, glow, shared: dict[str, str]) -> list[tuple[str, str]]:
        """Lookups run in the order in which they are written, in both features."""
        names = [name for name, _ in words]
        own = [name for name, _ in neural if name not in names]
        at = names.index("paint")
        return [(name, shared[name]) for name in names[:at] + own + names[at:] + [name for name, _ in glow]]

    def to_flat_lookups(self) -> str:
        blocks = []
        for sign in SIGNS:
            for level in range(1, LEVELS + 1):
                blocks.append(
                    f"lookup to_f{sign}{level} {{\n"
                    f"  sub {self.cls(self.bases)} by {self.cls(self.kind('f', sign, level))};\n"
                    f"}} to_f{sign}{level};"
                )
        return "\n".join(blocks)

    def feature_file(self, lexicon, tables: dict) -> str:
        words = self.lexicon_lookups(lexicon) + [
            ("exclaim", self.exclaim()),
            ("shout", self.shout()),
            ("boost", self.boost()),
            ("negate", self.negate()),
        ]
        helpers, neural = self.neural(tables, lexicon)
        glow = [("fade", self.fade()), ("lead_in", self.lead_in())]
        blocks = ["languagesystem DFLT dflt;", "languagesystem latn dflt;", self.to_flat_lookups()]
        blocks += [self.mark_lookups()[0], helpers]
        blocks += [
            f"lookup to_{colour_mark(v)} {{ sub {self.cls(WORD_MARKS)} by {colour_mark(v)}; }} to_{colour_mark(v)};"
            for v in range(-LEVELS, LEVELS + 1)
        ]
        shared = dict(words + neural + glow)  # calt and ss01 use the same marks and paint
        blocks += [f"lookup {name} useExtension {{\n{body}\n}} {name};" for name, body in self.in_order(words, neural, glow, shared)]
        for tag, lookups in (("calt", words + glow), ("ss01", neural + [w for w in words if w[0] in ("exclaim", "shout", "boost")] + glow)):
            blocks.append(f"feature {tag} {{\n" + "".join(f"  lookup {name};\n" for name, _ in lookups) + f"}} {tag};")
        return "\n".join(blocks)


# ---------- names ----------


def postscript_name(font: TTFont) -> str:
    """Geist-Medium becomes SentimentSans-Medium."""
    return font["name"].getDebugName(6).replace("Geist", FAMILY.replace(" ", ""))


def rename(font: TTFont) -> None:
    """Our own names, without Vercel's vendor ID, and without the names of Geist's stylistic sets, which are gone."""
    name = font["name"]
    version = font["head"].fontRevision
    ps_name = postscript_name(font)
    name.names = [record for record in name.names if record.nameID < 256]
    for record in name.names:
        if record.nameID in (1, 4, 16, 18):
            record.string = record.toUnicode().replace("Geist", FAMILY)
        elif record.nameID == 3:
            record.string = f"{version:.3f};{ps_name}"
        elif record.nameID == 6:
            record.string = ps_name
    font["OS/2"].achVendID = "NONE"
    name.setName(
        f"{FAMILY} is a modified version of Geist (SIL Open Font License 1.1). "
        "Sentiment data from the VADER lexicon (MIT License, C.J. Hutto).",
        10,
        3,
        1,
        0x409,
    )


def build(weight: str) -> str:
    """Build one weight. Returns a line for the log."""
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    font = TTFont(ROOT / f"vendor/geist/Geist-{weight}.ttf")
    cmap = font.getBestCmap()
    # A no-break space is the same glyph as a space, so every rule treats them alike. It keeps "not" and the word
    # after it on one line: Chrome and Safari shape a new line on its own, where "not" can't be seen.
    for table in font["cmap"].tables:
        if ord(" ") in table.cmap:
            table.cmap[0xA0] = table.cmap[ord(" ")]
    bases_by_char = {c: cmap[ord(c)] for c in CHARACTERS if ord(c) in cmap}
    missing = [c for c in CHARACTERS if ord(c) not in cmap]
    if missing:
        sys.exit(f"base font lacks {missing}")

    bases = list(dict.fromkeys(bases_by_char.values()))
    added = add_variant_glyphs(font, bases)
    variants_of: dict[str, list[str]] = {}
    for name, base in added:
        variants_of.setdefault(base, []).append(name)

    extend_gdef(font, added)
    extend_kerning(font, variants_of)
    add_colour_tables(font, added)

    tables = json.loads(NEURAL.read_text())
    add_marks(font, tables)

    lexicon = load_lexicon(set(CHARACTERS))
    rules = Rules(font, bases_by_char)
    fea = rules.feature_file(lexicon, tables)
    if weight == "Regular":
        (OUT_DIR / "sentiment.fea").write_text(fea, encoding="utf-8")

    del font["GSUB"]
    addOpenTypeFeaturesFromString(font, fea, tables=["GSUB"])
    rename(font)

    ps_name = postscript_name(font)
    font.save(OUT_DIR / f"{ps_name}.ttf")
    font.flavor = "woff2"
    font.save(OUT_DIR / f"{ps_name}.woff2")

    font["COLR"] = buildCOLR(colrv0_layers(font, added), version=0, glyphMap=font.getReverseGlyphMap())
    font["CPAL"] = build_palettes(colrv0_palette())
    font.flavor = None
    font.save(OUT_DIR / f"{ps_name}-COLRv0.ttf")
    font.flavor = "woff2"
    font.save(OUT_DIR / f"{ps_name}-COLRv0.woff2")
    words = sum(1 for t, _, _ in lexicon if t[0].isalpha())
    size = (OUT_DIR / f"{ps_name}.woff2").stat().st_size // 1024
    return f"{ps_name}: glyphs {len(font.getGlyphOrder())}, lexicon {len(lexicon)} ({words} words), woff2 {size} KB"


def stamp_demo() -> None:
    """Put a hash of each font in its URL in the demo. A cached older font has another palette, and shows wrong colours."""

    def stamped(match: re.Match) -> str:
        digest = hashlib.sha256((OUT_DIR / match[1]).read_bytes()).hexdigest()[:8]
        return f'url("../build/{match[1]}?v={digest}")'

    for page in DEMO.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        html = re.sub(r'url\("\.\./build/([\w-]+\.woff2)(?:\?v=\w+)?"\)', stamped, html)
        page.write_text(html, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for line in pool.map(build, WEIGHTS):
            print(line)
    stamp_demo()


if __name__ == "__main__":
    main()
