"""The Japanese lexicon: every written form of its words, and the endings that turn them around.

There is no word boundary to look at, so the font takes the longest form at each place, from left to right.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

# How each kind of word goes on. Only as far as needed to tell the word: the glow covers the rest of the ending.
ADJECTIVE = ["い", "く", "くて", "かった", "さ", "そう", "ければ", "すぎ"]
ICHIDAN = ["", "る", "た", "て"]
SURU = ["", "する", "した", "して", "し", "でき", "され"]
# Rows of the godan verbs: a, i, u, e, o, and the te form.
GODAN = {
    "う": ("わ", "い", "う", "え", "お", "って", "った"),
    "く": ("か", "き", "く", "け", "こ", "いて", "いた"),
    "ぐ": ("が", "ぎ", "ぐ", "げ", "ご", "いで", "いだ"),
    "す": ("さ", "し", "す", "せ", "そ", "して", "した"),
    "つ": ("た", "ち", "つ", "て", "と", "って", "った"),
    "ぬ": ("な", "に", "ぬ", "ね", "の", "んで", "んだ"),
    "ぶ": ("ば", "び", "ぶ", "べ", "ぼ", "んで", "んだ"),
    "む": ("ま", "み", "む", "め", "も", "んで", "んだ"),
    "る": ("ら", "り", "る", "れ", "ろ", "って", "った"),
}

# After a coloured word these turn it around: 楽しく|なかった, 不安|はない, 問題|ありません, 安心|できない.
LINKS = ["", "は", "も", "が", "では", "じゃ", "でも", "とは", "には", "の", "など", "なんて", "感が", "感は", "さが", "さは", "する", "することは", "することが"]
NEGATIVES = ["ない", "なかった", "なく", "なくて", "なければ", "なさ", "無い", "無く", "無かった", "ありません", "ありませんでした", "ございません", "ゼロ", "なし", "無し", "ねえ", "ねぇ", "ん"]
STEM_NEGATIVES = ["ない", "なかった", "なく", "なくて", "なければ", "ません", "ませんでした", "ず", "ずに", "なさそう", "ねえ"]
# With a word in between: 不満は|特にない, 魅力が|まったく感じられない.
ADVERBS = ["特に", "全く", "まったく", "全然", "あまり", "ほとんど", "何も", "一切", "ちっとも", "少しも", "まるで", "そんなに", "それほど", "ひとつも", "一つも"]
CORE_NEGATIVES = ["ない", "なかった", "なく", "ありません", "感じられない", "感じない", "持てない", "できない"]
# Verbs that only say that there is none of it.
VERB_NEGATIVES = {
    "に": ["なれない", "なれなかった", "なれません", "ならない", "ならなかった", "なりません", "思えない", "思えなかった", "思えません", "見えない", "見えなかった"],
    "とは": ["思えない", "思えなかった", "思えません", "思わない", "思わなかった", "思いません", "言えない", "言えなかった", "言えません", "いえない", "限らない"],
    "が": ["感じられない", "感じられなかった", "感じられません", "感じない", "持てない", "持てなかった", "持てません", "いかない", "いかなかった", "いきません", "足りない", "できない", "できなかった", "できません"],
    "は": ["感じられない", "感じない", "できない", "できません", "いらない", "いりません", "持てない", "思わない"],
    "": ["いらない", "いりません", "要らない", "いらず"],
}
# But not in these.
NOT_NEGATIVE = ["なくらい", "なくせに", "ないと", "なくちゃ", "なくては", "なければなら", "ないわけ", "ないこともない"]


def forms(word: str, kind: str) -> list[str]:
    if kind == "i" and word.endswith("い"):
        # いい goes on as よくない, よかった
        stems = [word[:-1]] if not word.endswith("いい") else [word[:-1], word[:-2] + "よ"]
        return [s + e for s in stems for e in ADJECTIVE if s + e != "いみ" and len(s + e) > 1]
    if kind == "v1" and word.endswith("る"):
        return [word[:-1] + e for e in ICHIDAN if len(word[:-1] + e) > 1]
    if kind == "v5" and word[-1] in GODAN:
        a, i, u, e, o, te, ta = GODAN[word[-1]]
        ends = [a, i, u, e, te, ta]
        return [word[:-1] + x for x in ends]
    if kind == "vs":
        return [word + e for e in SURU]
    return [word]


def suffixes() -> list[str]:
    out = [link + n for link in LINKS for n in NEGATIVES if not (n == "ん")]
    out += STEM_NEGATIVES + ["は" + n for n in STEM_NEGATIVES[:4]]
    out += [s + n for s in ("し", "でき", "してい", "しては", "せ", "い", "は", "たく", "られ", "れ") for n in STEM_NEGATIVES]
    out += [link + adverb + n for link in ("は", "が", "も", "") for adverb in ADVERBS for n in CORE_NEGATIVES]
    out += [link + n for link, verbs in VERB_NEGATIVES.items() for n in verbs]
    return sorted(set(out), key=lambda s: (-len(s), s))


def load() -> dict[str, int]:
    """Every form and its score, -3 to 3. 0 is a neutral word that only keeps a shorter one from matching."""
    out: dict[str, int] = {}
    rows = [line.split("\t") for line in (HERE / "lexicon.tsv").read_text(encoding="utf-8").splitlines() if line]
    for word, kind, score in rows:
        for form in forms(word, kind):
            if form != word:
                out.setdefault(form, int(score))
    for word, _, score in rows:  # a word of its own wins over a form of another
        out[word] = int(score)
    return out
