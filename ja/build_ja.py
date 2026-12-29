"""Sentiment Sans JP: a font that colours Japanese words by sentiment. A prototype.

Build:  .venv/bin/python -I ja/build_ja.py

As src/build.py, with these differences, because Japanese has no spaces and thousands of characters:
  words    one lookup: the longest form of a word in ja/lexicon.tsv at each place, from left to right.
           Neutral words in the lexicon use up their characters, so that nothing matches inside them
  negate   the negation comes after the word: 楽しく|なかった. The word flips, and the ending joins it
  glow     only two characters long, so that a character needs 12 coloured glyphs instead of 48

The ss01 feature colours by a small recurrent neural network instead (ja/train_ja.py, ja/neural.json). A glyph for
every character in every state would be far too many, so the states are on glyphs of their own, without width:
  mark     every character gets an empty mark before it: 楽しい -> mk 楽 mk し mk い
  units    the mark of each unit gets the unit's class, and the marks inside it become ct, which the next lookups skip
  back     right to left (rsub). (state of the next unit, class) -> state. Only the marks count, the characters are skipped
  step     left to right. (state of the unit before, state from the right) -> state
  level    state -> colour, on the mark
  paint    each character takes the colour of the mark before it, and the marks go away
Then fade and lead_in, as in calt.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import build as latin  # noqa: E402
import words as japanese  # noqa: E402
from fontTools import subset  # noqa: E402
from fontTools.colorLib.builder import buildCOLR  # noqa: E402
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString  # noqa: E402
from fontTools.ttLib import TTFont, newTable  # noqa: E402
from fontTools.ttLib.tables import otTables as ot  # noqa: E402
from fontTools.ttLib.tables._g_l_y_f import Glyph  # noqa: E402
from fontTools.varLib.instancer import instantiateVariableFont  # noqa: E402

SOURCE = HERE.parent / "vendor/noto-sans-jp/NotoSansJP.ttf"
OUT = HERE.parent / "build"
NAME = "SentimentSansJP-Regular"
NEURAL = HERE / "neural.json"
SIGNS = latin.SIGNS
# 2: the glow is two characters long, 1: one.
LEVELS = 2
latin.LEVELS = LEVELS
latin.GLOW_TAIL = {0: 0.0, 1: 0.6}
RULES_PER_SUBTABLE = 400


def characters() -> list[str]:
    """Kana, ASCII, punctuation and the kanji of JIS X 0208 level 1, and what else the lexicon has."""
    kanji = [bytes([0xA0 + row, 0xA0 + cell]) for row in range(16, 48) for cell in range(1, 95)]
    out = {b.decode("euc_jp", "ignore") for b in kanji} - {""}
    out |= {chr(c) for c in [*range(0x20, 0x7F), *range(0x3041, 0x3097), *range(0x30A1, 0x30FD)]}
    out |= set("、。・「」『』（）！？〜～…―々　：；")
    out |= {c for word in japanese.load() for c in word}
    return sorted(out)


def base_font(chars: list[str]) -> TTFont:
    font = instantiateVariableFont(TTFont(SOURCE), {"wght": 400})
    options = subset.Options()
    options.layout_features = ["kern"]
    options.name_IDs = ["*"]
    options.glyph_names = True
    subsetter = subset.Subsetter(options)
    subsetter.populate(text="".join(chars))
    subsetter.subset(font)
    return font


class Rules:
    def __init__(self, base: dict[str, str]):
        self.base = base
        self.bases = list(dict.fromkeys(base.values()))

    @staticmethod
    def cls(glyphs) -> str:
        return "[" + " ".join(glyphs) + "]"

    def kind(self, kind: str, sign: str, level: int) -> list[str]:
        return [latin.variant(b, kind, sign, level) for b in self.bases]

    def helpers(self) -> str:
        out = [
            f"lookup to_f{s}{l} {{ sub {self.cls(self.bases)} by {self.cls(self.kind('f', s, l))}; }} to_f{s}{l};"
            for s in SIGNS
            for l in range(1, LEVELS + 1)
        ]
        # Does nothing: it only makes a rule use up its characters.
        out.append(f"lookup keep {{ sub {self.base['一']} by {self.base['一']}; }} keep;")
        return "\n".join(out)

    def words(self, lexicon: dict[str, int]) -> str:
        # Words with the same first character have to be in the same subtable, longest first.
        lines, count, first = [], 0, ""
        for word, score in sorted(lexicon.items(), key=lambda e: (e[0][0], -len(e[0]), e[0])):
            if word[0] != first and count >= RULES_PER_SUBTABLE:
                lines.append("subtable;")
                count = 0
            first = word[0]
            count += 1
            to = f"to_f{'p' if score > 0 else 'n'}{min(LEVELS, abs(score))}" if score else "keep"
            lines.append("sub " + " ".join(f"{self.base[c]}' lookup {to}" for c in word) + ";")
        return "\n".join(lines)

    def negate(self) -> list[tuple[str, str]]:
        flat = {s: [g for l in range(1, LEVELS + 1) for g in self.kind("f", s, l)] for s in SIGNS}
        other = {"p": "n", "n": "p"}
        text = lambda s: " ".join(self.base[c] for c in s)  # noqa: E731
        marked = lambda s: " ".join(self.base[c] + "'" for c in s)  # noqa: E731
        either = self.cls(flat["p"] + flat["n"])
        # The ending takes the colour first, of the word turned around.
        ending = [f"ignore sub {either} {self.base[s[0]]}' {text(s[1:])};" for s in japanese.NOT_NEGATIVE]
        for suffix in japanese.suffixes():
            for sign in SIGNS:
                glyphs = " ".join(f"{self.base[c]}' lookup to_f{other[sign]}1" for c in suffix)
                ending.append(f"sub {self.cls(flat[sign])} {glyphs};")
        # Then the word itself, from right to left: it is next to a glyph of the other colour now.
        word = []
        for sign in SIGNS:
            word.append(f"rsub {self.cls(flat[sign])}' {self.cls(self.kind('f', other[sign], 1))} by {self.cls(self.kind('f', other[sign], 1) * LEVELS)};")
        return [("negate_ending", "\n".join(ending)), ("negate_word", "\n".join(word))]

    def glow(self) -> list[tuple[str, str]]:
        fade, lead_in = [], []
        for sign in SIGNS:
            for level in range(1, LEVELS + 1):
                before = self.kind("f", sign, level) + (self.kind("d", sign, level + 1) if level < LEVELS else [])
                after = self.kind("f", sign, level) + (self.kind("u", sign, level + 1) if level < LEVELS else [])
                fade.append(f"sub {self.cls(before)} {self.cls(self.bases)}' by {self.cls(self.kind('d', sign, level))};")
                lead_in.append(f"rsub {self.cls(self.bases)}' {self.cls(after)} by {self.cls(self.kind('u', sign, level))};")
        return [("fade", "\n".join(fade)), ("lead_in", "\n".join(lead_in))]

    def units(self, lexicon: dict[str, int], tables: dict) -> str:
        """The same units as tokenise() in ja/train_ja.py."""
        classes, other = tables["units"], tables["units"]["<other>"]
        units = {u: classes.get(u, other) for u in tables["parts"]}
        units |= {w: classes[f"<{s}>"] if s else classes.get(w, other) for w, s in lexicon.items()}
        for c in self.base:
            units.setdefault(c, classes.get(c, other))
        lines, count, first = [], 0, ""
        for unit, c in sorted(units.items(), key=lambda e: (e[0][0], -len(e[0]), e[0])):
            if any(char not in self.base for char in unit) or unit in tables["ends"]:
                continue
            if unit[0] != first and count >= RULES_PER_SUBTABLE:
                lines.append("subtable;")
                count = 0
            first = unit[0]
            count += 1
            # The marks and the characters after the first one are used up, too: "keep" does nothing to them.
            rest = "".join(f" mk' lookup to_ct {self.base[char]}'" for char in unit[1:])
            lines.append(f"sub mk' lookup to_w{c} {self.base[unit[0]]}'{rest};")
        return "\n".join(lines)

    def neural(self, lexicon: dict[str, int], tables: dict) -> tuple[str, list[tuple[str, str]]]:
        """(helper lookups, lookups)"""
        back, following, levels = tables["back"], tables["next"], tables["levels"]
        classes, back_states, states = range(len(back[0])), range(len(back)), range(len(following))
        w, m, h = (self.cls(f"{k}{i}" for i in r) for k, r in (("w", classes), ("m", back_states), ("h", states)))
        helpers = [f"lookup to_ct {{ sub mk by ct; }} to_ct;"]
        helpers += [f"lookup to_w{c} {{ sub mk by w{c}; }} to_w{c};" for c in classes]
        # From m to h, for each state of the unit before.
        helpers += [
            f"lookup step_{s} {{ " + " ".join(f"sub m{i} by h{t};" for i, t in enumerate(following[s])) + f" }} step_{s};"
            for s in states
        ]
        # The end of a sentence keeps its mk, and mk stops both directions.
        only_marks = "lookupflag IgnoreBaseGlyphs IgnoreLigatures;\n"
        right = [f"rsub {w}' m{s} by {self.cls(f'm{t}' for t in back[s])};" for s in back_states]
        right.append(f"rsub {w}' by {self.cls(f'm{t}' for t in back[0])};")
        left = [f"sub h{s} {m}' lookup step_{s};" for s in states] + [f"sub {m}' lookup step_0;"]
        level = [f"sub h{s} by {self.colour_mark(levels[s])};" for s in states]
        spread = [f"sub {self.colour_mark(v)} ct' by {self.colour_mark(v)};" for v in (-2, -1, 1, 2)]
        paint = [
            f"sub {self.colour_mark(v)} {self.cls(self.bases)}' by {self.cls(self.kind('f', 'p' if v > 0 else 'n', abs(v)))};"
            for v in (-2, -1, 1, 2)
        ]
        lookups = [
            ("mark", "\n".join(f"sub {b} by mk {b};" for b in self.bases)),
            ("units", self.units(lexicon, tables)),
            ("back", only_marks + "\n".join(right)),
            ("step", only_marks + "\n".join(left)),
            ("level", "\n".join(level)),
            ("spread", "lookupflag IgnoreBaseGlyphs;\n" + "\n".join(spread)),
            ("paint", "\n".join(paint)),
            ("unmark", "\n".join(f"sub {g} by NULL;" for g in ["mk", "ct", *(self.colour_mark(v) for v in (-2, -1, 0, 1, 2))])),
        ]
        return "\n".join(helpers), lookups

    @staticmethod
    def colour_mark(level: int) -> str:
        return "c0" if level == 0 else f"c{'p' if level > 0 else 'n'}{abs(level)}"

    def feature_file(self, lexicon: dict[str, int], tables: dict) -> str:
        words, glow = [("words", self.words(lexicon)), *self.negate()], self.glow()
        helpers, neural = self.neural(lexicon, tables)
        scripts = "\n".join(f"languagesystem {s} dflt;" for s in ("DFLT", "hani", "kana", "latn"))
        blocks = [scripts, self.helpers(), helpers]
        blocks += [f"lookup {name} useExtension {{\n{body}\n}} {name};" for name, body in words + neural + glow]
        for tag, lookups in (("calt", words + glow), ("ss01", neural + glow)):
            blocks.append(f"feature {tag} {{\n" + "".join(f"  lookup {name};\n" for name, _ in lookups) + f"}} {tag};")
        return "\n".join(blocks)


def add_marks(font: TTFont, tables: dict) -> None:
    """The glyphs that carry the network. GDEF tells them from characters, so that lookups can skip either."""
    names = ["mk", *(f"w{i}" for i in range(len(tables["back"][0]))), *(f"m{i}" for i in range(len(tables["back"])))]
    names += [f"h{i}" for i in range(len(tables["next"]))] + [Rules.colour_mark(v) for v in (-2, -1, 0, 1, 2)]
    kinds = {name: 1 for name in font.getGlyphOrder()} | {name: 3 for name in names} | {"ct": 2}
    for name in [*names, "ct"]:
        glyph = Glyph()
        glyph.numberOfContours = 0
        font["glyf"][name] = glyph
        font["hmtx"][name] = (0, 0)
    font.setGlyphOrder(list(font["glyf"].glyphOrder))
    font["GDEF"] = newTable("GDEF")
    gdef = font["GDEF"].table = ot.GDEF()
    gdef.Version = 0x00010000
    gdef.AttachList = gdef.LigCaretList = gdef.MarkAttachClassDef = None
    gdef.GlyphClassDef = ot.GlyphClassDef()
    gdef.GlyphClassDef.classDefs = kinds


def rename(font: TTFont) -> None:
    names = font["name"]
    names.names = [n for n in names.names if n.nameID in (0, 13, 14)]
    family = "Sentiment Sans JP"
    strings = {1: family, 2: "Regular", 3: f"1.000;{NAME}", 4: family, 5: "Version 1.000", 6: NAME}
    strings[10] = f"{family} is a modified version of Noto Sans JP (SIL Open Font License 1.1)."
    for number, string in strings.items():
        names.setName(string, number, 3, 1, 0x409)
    if "STAT" in font:
        del font["STAT"]


def save(font: TTFont, name: str) -> int:
    font.flavor = None
    font["post"].formatType = 2.0  # with glyph names, for ja/check.py
    font["post"].extraNames, font["post"].mapping = [], {}
    font.save(OUT / f"{name}.ttf")
    font["post"].formatType = 3.0
    font.flavor = "woff2"
    font.save(OUT / f"{name}.woff2")
    return (OUT / f"{name}.woff2").stat().st_size // 1024


def main() -> None:
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    lexicon = japanese.load()
    chars = characters()
    font = base_font(chars)
    cmap = font.getBestCmap()
    base = {c: cmap[ord(c)] for c in chars if ord(c) in cmap}
    dropped = [w for w in lexicon if any(c not in base for c in w)]
    lexicon = {w: s for w, s in lexicon.items() if w not in set(dropped)}
    added = latin.add_variant_glyphs(font, list(dict.fromkeys(base.values())))
    latin.add_colour_tables(font, added)
    for tag in ("GSUB", "GPOS", "GDEF", "vhea", "vmtx", "VORG", "BASE", "DSIG"):
        if tag in font:
            del font[tag]
    tables = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else NEURAL).read_text(encoding="utf-8"))
    add_marks(font, tables)
    fea = Rules(base).feature_file(lexicon, tables)
    addOpenTypeFeaturesFromString(font, fea, tables=["GSUB"])
    rename(font)
    size = save(font, NAME)
    font["COLR"] = buildCOLR(latin.colrv0_layers(font, added), version=0, glyphMap=font.getReverseGlyphMap())
    font["CPAL"] = latin.build_palettes(latin.colrv0_palette())
    save(font, f"{NAME}-COLRv0")
    print(f"{NAME}: glyphs {len(font.getGlyphOrder())}, forms {len(lexicon)}, dropped {dropped[:5]}, woff2 {size} KB")


if __name__ == "__main__":
    main()
