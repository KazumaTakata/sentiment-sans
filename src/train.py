"""Train the network behind the ss01 feature. Writes src/neural.json.

    python src/train.py <folder with marked.tsv> [seed] [out.json]      (needs torch; about 10 minutes)

For each word: is it positive, negative or plain, here? NEURONS binary neurons read the text from right to left, and
NEURONS more read that from left to right. Words fall into CLASSES learned classes. So the network is exactly a few
tables, and src/build.py writes them as substitutions.

It learns from
  marked.tsv          reviews coloured by a large model (src/teach.py)
  src/annotated.json  texts marked by Claude
  practice()          made-up sentences with "not"
A common word has an embedding of its own. A rare one comes in as its rating (src/ratings.json, VADER), and so does the
[marked] word of a phrase in src/phrases.tsv: "a [heart] stopping" is <3>, whatever "heart" is alone. "not", "isn't", "wouldn't" and so on all come in as <not>, and
the first neuron of the second direction is told to remember it until the word that it turns (negated()).
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
VADER = HERE.parent / "vendor/vader/vader_lexicon.txt"

NEURONS = 8
CLASSES = 128
EMBEDDING = 32
HIDDEN = 192
STEPS = 24000
WARM_STEPS = STEPS // 5  # without rounding to neurons and classes
BATCH = 384
COMMON_WORDS = 16000
SPECIAL = ["<other>", "<-3>", "<-2>", "<-1>", "<1>", "<2>", "<3>", "<0>", "<not>"]
WORD = re.compile(r"(?<![a-z0-9'])[a-z]+(?:'[a-z]+)*(?![0-9])")
SENTENCE_END = re.compile(r"[.!?]")
LONGEST_PHRASE = 6

# "not" and its like are left to the network: a rating of their own would hide what they do.
UNRATED = ["not", "no", "never", "cannot", "dont", "without", "hardly", "barely", "nor", "neither", "nothing", "isn't", "wasn't", "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "aren't", "weren't", "hasn't", "haven't", "ain't", "too"]

NOT = ["not", "never", "isn't", "wasn't", "aren't", "weren't", "don't", "doesn't", "didn't", "won't"]
LINKS = {"not": ["is", "was", "are", "were", "am"], "never": ["is", "was", "were"]}
SUBJECTS = ["i", "it", "they", "we", "he", "she", "you", "the food", "the staff", "this film", "the room", "the story", "that"]
ENDS = ["", "", "", "it", "at all", "to me", "this time", "about it", "for a while", "the place", "today", "now"]
FILLERS = [[], [], [], ["a"], ["very"], ["that"], ["so"], ["really"], ["even"]]
BE = [["is"], ["was"], ["are"], ["were"], []]
# {} is the word. After - it turns, after + it keeps its sign: "never been so happy" is happy.
FRAMES = """
- 3 {not} {fill} {}
- 1 {not} think {it} {be} {fill} {}
- 1 {not} believe {it} {be} {fill} {}
- 1 {not} find {it} {fill} {}
- 1 nobody {be} {}
- 1 no one {be} {}
- 1 nothing {be} {}
- 1 hardly {}
+ 1 have never been so {}
+ 1 has never felt so {}
+ 3 {be} {fill} {}
+ 1 think {it} {be} {fill} {}
+ 1 {not} know but {it} {be} {}
+ 1 {not} wait and {it} {be} {}
+ 1 {not} only {}
"""
FRAMES = [(line[0] == "+", int(line[2]), line[4:]) for line in FRAMES.strip().splitlines()]
LOWEST = {"nicer": 1, "better": 1, "kinder": 1, "happier": 1, "easier": 1, "friendlier": 1, "smoother": 1, "sweeter": 1, "warmer": 1, "prouder": 1, "worse": -1, "ruder": -1, "sadder": -1, "uglier": -1, "slower": -1, "duller": -1, "angrier": -1, "colder": -1, "nastier": -1, "harder": -1}
# In reviews it is mostly "kind of".
KIND = [("the staff {be} kind", 1), ("{it} {be} kind to me", 1), ("{it} {be} very kind and helpful", 1), ("be kind", 1), ("a kind man", 1), ("kind people", 1), ("{it} {be} kind", 1), ("{it} {be} kind of a film", 0), ("this kind of thing", 0), ("what kind of place", 0), ("some kind of joke", 0), ("the kind that you know", 0), ("{it} {be} kind of there", 0)]


def practice(lexicon, vocabulary, count):
    """Made-up sentences for what "not" does, in the form of marked.tsv: 9900 is positive, 99 negative."""
    words = [w for w in vocabulary if abs(lexicon.get(w, 0)) >= 2 and w not in NOT]

    def fill(frame: str) -> list[str]:
        no = random.choice(NOT)
        parts = {
            "{not}": ([random.choice(LINKS[no])] if no in LINKS and "{not} {" in frame else []) + [no],
            "{fill}": random.choice(FILLERS),
            "{be}": random.choice(BE[:-1]),
            "{it}": random.choice(SUBJECTS).split(),
        }
        return [w for part in frame.split() for w in parts.get(part, [part])]

    rows = []
    for _ in range(count):
        subject, end = random.choice(SUBJECTS).split(), random.choice(ENDS).split()
        kind = random.random()
        if kind < 0.05:
            text, sign = random.choice(KIND)
            units = fill(text)
            at, end = units.index("kind"), []
        elif kind < 0.15:
            w = random.choice(list(LOWEST))
            before = subject + [random.choice(["could", "couldn't"])]
            before += (["not"] if before[-1] == "could" else []) + random.choice([["be"], ["have", "been"], ["have", "been", "any"]])
            units, at, sign = before + [w], len(before), LOWEST[w]
        elif kind < 0.45:  # Anything between "not" and the word.
            w = random.choice(words)
            no = random.choice(sorted(NOT_WORDS) + ["nothing", "none", "nobody", "hardly"] * 2)
            before = random.choices(BETWEEN, k=random.randint(0, 3)) + [no] + random.choices(BETWEEN, k=random.randint(0, 5))
            sign = -1 if lexicon[w] > 0 else 1
            if random.random() < 0.3:  # Another part begins: the "not" is over.
                before += [random.choice(["but", "because", "although", "and"])] + random.choices(BETWEEN, k=random.randint(1, 3))
                sign = -sign
            units, at = before + [w], len(before)
        elif kind < 0.52:  # Without a sentence around it: "Not good at all.", "Be brave.", "Perfect."
            w = random.choice(words)
            before = random.choice([[], ["be"], ["so"], ["not"], ["not", "very"], ["a"], ["never"]])
            sign = (1 if lexicon[w] > 0 else -1) * (-1 if before and before[0] in NOT else 1)
            units, at = before + [w], len(before)
            end = random.choice([[], [], ["at", "all"], ["enough"], ["and", "simple"]])
        else:
            w = random.choice(words)
            keeps, _, frame = random.choices(FRAMES, [weight for _, weight, _ in FRAMES])[0]
            before = fill(frame.removesuffix(" {}"))
            if not frame.startswith(("nobody", "no one", "nothing")):
                before = subject + before
            sign = (1 if lexicon[w] > 0 else -1) * (1 if keeps else -1)
            units, at = before + [w], len(before)
        marks = [0] * len(units)
        marks[at] = {1: 9900, -1: 99, 0: 0}[sign]
        rows.append((units + end, marks + [0] * len(end)))
    return rows


CONTRACTIONS = "is was are were do does did has have had wo would ca could should must need ai might".split()
NOT_WORDS = {"not", "cannot", "dont", "didnt", "isnt", "wasnt", "doesnt", "cant", "wont", *(f"{w}n't" for w in CONTRACTIONS)}
OTHER_NOT = {"no", "never", "nobody", "nothing", "none", "neither", "nor", "hardly", "barely", "without"}
RESETS = {"but", "because", "although", "though", "and", "while", "only", "just", "however", "or"}
SCOPE = 7
# Between "not" and its word almost anything can stand.
BETWEEN = "say think believe find it it this that the a an is was were be been being to of in at all look feel seem sound anything something very so really exactly particularly quite even my your our their me you us one any for as about with there they he she we would call".split()


def under_not(words: tuple[str, ...]) -> bool:
    """Is what comes after these words turned?"""
    turned = False
    for w in words:
        turned = w in NOT_WORDS or w in OTHER_NOT or (turned and w not in RESETS)
    return turned


def negated(units: list[str], lexicon: dict[str, int]) -> list[int]:
    """For each word: is the text after it still under a "not"? 1, 0, or -1 for unclear: "never been so happy"."""
    out, left = [], 0
    for u in units:
        if u in NOT_WORDS or u in OTHER_NOT:
            left = SCOPE
        elif u in RESETS or u in lexicon or u[0] == "<":
            left = 0
        else:
            left = max(0, left - 1)
        out.append(-1 if "never" in units else int(left > 0))
    return out


def ratings() -> dict[str, int]:
    """-3 to 3: Claude's rating, and VADER's for the words that Claude has not seen."""
    judged = json.loads((HERE / "ratings.json").read_text())
    out = {}
    for line in VADER.read_text(encoding="utf-8").splitlines():
        word, mean = line.split("\t")[:2]
        word, mean = word.lower(), float(mean)
        if WORD.fullmatch(word) and len(word) > 2 and word not in judged["seen"] and abs(mean) >= 0.9:
            out[word] = (1 if mean > 0 else -1) * max(1, min(3, round(abs(mean) * 0.9)))
    return {w: s for w, s in (out | judged["scores"]).items() if w not in UNRATED}


def load_phrases() -> dict[tuple[str, ...], tuple[int, int]]:
    """{words: (place of the marked word, score)}

    "not [good]" is -2, but the network turns the word itself, so there it gets the score from before the "not": 2.
    """
    out = {}
    for line in (HERE / "phrases.tsv").read_text().splitlines():
        phrase, score = line.split("\t")
        words = phrase.split(" ")
        at = [w[0] == "[" for w in words].index(True)
        plain = tuple(w.strip("[]") for w in words)
        out[plain] = (at, -int(score) if at and under_not(plain[:at]) else int(score))
    return out


PHRASES = load_phrases()


def units_of(sentence: str) -> list[str]:
    """The words, or <score> for the marked word of a phrase. The longest phrase wins, as in the font."""
    places = [m.span() for m in WORD.finditer(sentence)]
    words = [sentence[a:b] for a, b in places]
    best: dict[int, tuple[int, int]] = {}
    for i in range(len(words)):
        for size in range(2, LONGEST_PHRASE + 1):
            if i + size > len(words) or sentence[places[i + size - 2][1] : places[i + size - 1][0]] not in (" ", "-"):
                break
            if found := PHRASES.get(tuple(words[i : i + size])):
                at, score = i + found[0], found[1]
                if size >= best.get(at, (0, 0))[0]:
                    best[at] = (size, score)
    return [f"<{best[i][1]}>" if i in best else w for i, w in enumerate(words)]


def sentences(text: str, marks: list[int], shortest: int = 1) -> list[tuple[list[str], list[int]]]:
    """(units, their marks) for each sentence, or nothing if the marks don't fit the words."""
    out, at = [], 0
    for sentence in SENTENCE_END.split(text.lower()):
        units = units_of(sentence)
        if len(units) >= shortest:
            out.append((units, marks[at : at + len(units)]))
        at += len(units)
    return out if at == len(marks) else []


class Network(nn.Module):
    def __init__(self, units: int):
        super().__init__()
        self.embedding = nn.Embedding(units, EMBEDDING)
        nn.init.normal_(self.embedding.weight, std=0.3)
        self.codes = nn.Parameter(torch.randn(CLASSES, EMBEDDING) * 0.3)
        self.back = nn.Sequential(nn.Linear(NEURONS + EMBEDDING, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, NEURONS))
        self.step = nn.Sequential(nn.Linear(2 * NEURONS, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, NEURONS))
        self.readout = nn.Linear(NEURONS, 3)

    def classes(self, ids):
        return torch.cdist(self.embedding(ids), self.codes).argmin(-1)

    def advance(self, cell, state, given, quantise=True, first=None):
        raw = cell(torch.cat([state, given], -1))
        if first is not None:
            first.append(raw[:, 0])
        z = torch.tanh(raw)
        return z + (torch.where(z >= 0, 1.0, -1.0) - z).detach() if quantise else z

    def forward(self, ids, mask, quantise):
        e, loss = self.embedding(ids), 0.0
        if quantise:
            flat = e.reshape(-1, EMBEDDING)
            code = self.codes[torch.cdist(flat, self.codes).argmin(-1)].reshape(e.shape)
            loss = F.mse_loss(code, e.detach()) + 0.25 * F.mse_loss(e, code.detach())
            e = e + (code - e).detach()
        m = e.new_full((len(ids), NEURONS), -1.0)
        following = []
        for t in reversed(range(ids.shape[1])):
            m = torch.where(mask[:, t, None], self.advance(self.back, m, e[:, t], quantise), m)
            following.append(m)
        h = e.new_full((len(ids), NEURONS), -1.0)
        out, first = [], []
        for m in reversed(following):
            h = self.advance(self.step, h, m, quantise, first)
            out.append(self.readout(h))
        return torch.stack(out, 1), loss, torch.stack(first, 1)


def table(cell: nn.Module, net: Network, states: torch.Tensor, inputs: torch.Tensor) -> list[list[int]]:
    pairs = (states.repeat_interleave(len(inputs), 0), inputs.repeat(len(states), 1))
    bits = (net.advance(cell, *pairs) > 0).long()
    return (bits * 2 ** torch.arange(NEURONS)).sum(-1).reshape(len(states), len(inputs)).tolist()


@torch.no_grad()
def export(net: Network, vocabulary: dict[str, int], lexicon: dict[str, int]) -> dict:
    """The network as tables: exact, because its states and classes are few."""
    states = torch.tensor([[1.0 if s >> i & 1 else -1.0 for i in range(NEURONS)] for s in range(2**NEURONS)])
    classes = net.classes(torch.arange(len(vocabulary))).tolist()
    units = {u: classes[i] for u, i in vocabulary.items()}
    units |= {w: units[rated(w, lexicon)] for w in lexicon if w not in units}
    units |= {w: units["<not>"] for w in NOT_WORDS}
    return {
        "units": units,
        "back": table(net.back, net, states, net.codes),
        "next": table(net.step, net, states, states),
        "levels": [0] * len(states),
        "phrases": {" ".join(f"[{w}]" if i == at else w for i, w in enumerate(k)): units[f"<{v}>"] for k, (at, v) in PHRASES.items()},
    }


def rated(word: str, lexicon: dict[str, int]) -> str:
    base = word.split("'")[0]
    return f"<{lexicon[word]}>" if word in lexicon else f"<{lexicon[base]}>" if base in lexicon else word


def final_states(tables: dict, units: list[str]) -> list[int]:
    known, other = tables["units"], tables["units"]["<other>"]
    m, following = 0, []
    for unit in reversed(units):
        m = tables["back"][m][known.get(unit, known.get(unit.split("'")[0], other))]
        following.append(m)
    h, out = 0, []
    for m in reversed(following):
        h = tables["next"][h][m]
        out.append(h)
    return out


def choose_levels(tables: dict, rows) -> float:
    """Colour each state by what the words that end up in it mostly are. Returns the F1 against the marks."""
    count, positive, negative, seen = [1e-9] * 2**NEURONS, [0.0] * 2**NEURONS, [0.0] * 2**NEURONS, []
    for units, marks in rows:
        for h, mark in zip(final_states(tables, units), marks):
            p, n = mark // 100 / 99, mark % 100 / 99
            count[h], positive[h], negative[h] = count[h] + 1, positive[h] + p, negative[h] + n
            seen.append((h, 0 if p + n < 0.5 else 1 if p > n else -1))
    best = -1.0
    for least in (0.28, 0.31, 0.34, 0.37, 0.4, 0.43, 0.46, 0.49, 0.52, 0.55, 0.58):
        levels = []
        for c, p, n in zip(count, positive, negative):
            # More glow for what is nearly always coloured.
            levels.append(0 if (p + n) / c < least else (1 if p > n else -1) * (5 if max(p, n) / c > 0.75 else 3))
        right = sum(levels[h] * sign > 0 for h, sign in seen)
        coloured = sum(levels[h] != 0 for h, _ in seen) + sum(sign != 0 for _, sign in seen)
        if (f1 := 2 * right / max(1, coloured)) > best:
            best, tables["levels"] = f1, levels
    return best


def f1(tables: dict, rows) -> float:
    """Against the marks: right are the words with the right colour."""
    right = coloured = 0
    for units, marks in rows:
        for h, mark in zip(final_states(tables, units), marks):
            p, n, level = mark // 100, mark % 100, tables["levels"][h]
            sign = 0 if p + n < 50 else 1 if p > n else -1
            right += level * sign > 0
            coloured += (level != 0) + (sign != 0)
    return 2 * right / max(1, coloured)


def choose_classes(tables: dict, lexicon: dict[str, int]) -> dict[int, float]:
    """Give each strong rating the class that does best in made-up sentences, with and without a "not".

    How strong a word is does not matter here: src/build.py takes that from the rating.
    """
    units, old, best = tables["units"], dict(tables["units"]), {}
    rows = practice(lexicon, {w: 0 for w in lexicon if w in units}, 6000)
    for sign in (1, -1):
        tests = []
        for words, marks in rows:
            at = next((i for i, w in enumerate(words) if lexicon.get(w, 0) * sign >= 2 and marks[i]), None)
            if at is not None:
                tests.append((words[:at] + ["<try>"] + words[at + 1 :], at, 1 if marks[at] == 9900 else -1))
        scores = {}
        for c in range(CLASSES):
            units["<try>"] = c
            scores[c] = sum(tables["levels"][final_states(tables, w)[at]] * wanted > 0 for w, at, wanted in tests[:700])
        c = max(scores, key=scores.get)
        best[sign] = scores[c] / len(tests[:700])
        for score in (2, 3):
            units[f"<{sign * score}>"] = c
    del units["<try>"]
    # Rare words and phrases that came in as a rating.
    for w, score in lexicon.items():
        if abs(score) >= 2 and old.get(w) == old[f"<{score}>"]:
            units[w] = units[f"<{score}>"]
    for words, (at, score) in PHRASES.items():
        if abs(score) >= 2:
            tables["phrases"][" ".join(f"[{w}]" if i == at else w for i, w in enumerate(words))] = units[f"<{score}>"]
    return best


def mend(tables: dict, lexicon: dict[str, int], rows) -> list[str]:
    """A word can end up in a class with words of the other sign ("afraid" with "friendly").

    Where plain sentences show that, and the reviews don't call for it either, the word gets the class of its rating.
    So does a word that stays plain although it is strong, in the reviews as well, and one that a "not" doesn't turn.
    """
    totals: dict[str, list[float]] = {}
    for units, marks in rows:
        for u, mark in zip(units, marks):
            total = totals.setdefault(u, [0, 0.0])
            total[0], total[1] = total[0] + 1, total[1] + (mark // 100 - mark % 100) / 99
    turned = [("it was not", ""), ("it isn't", "at all"), ("i don't think it is", "")]
    frames = [("i was", "today"), ("it was so", "there"), ("the room was", ""), ("they are", "")]
    mended = []
    for word, score in lexicon.items():
        sign = 1 if score > 0 else -1
        count, total = totals.get(word, (1, 0.0))
        if word not in tables["units"] or total / count * sign < -0.3:
            continue
        found, under_not = [], []
        for before, after in frames + turned:
            units = before.split() + [word] + after.split()
            level = tables["levels"][final_states(tables, units)[len(before.split())]]
            (found if (before, after) in frames else under_not).append(level * sign)
        ignored = not any(found) and abs(score) >= 2 and total / count * sign > 0.3
        stuck = sum(v > 0 for v in found) >= 2 and sum(v > 0 for v in under_not) >= 2
        if sum(v < 0 for v in found) >= 2 or ignored or stuck:
            tables["units"][word] = tables["units"][f"<{score if not stuck else 3 * sign}>"]
            mended.append(word)
    return mended


def main() -> None:
    folder = Path(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    path = sys.argv[3] if len(sys.argv) > 3 else HERE / "neural.json"
    torch.manual_seed(seed)
    random.seed(seed)
    lexicon = ratings()

    taught, counts = [], {}
    for line in (folder / "marked.tsv").read_text(encoding="utf-8").splitlines():
        marks, text = line.split("\t")
        rows = sentences(text, [int(v) for v in marks.split()], shortest=2)
        taught += rows
        for units, _ in rows:
            for u in units:
                counts[u] = counts.get(u, 0) + 1
    as_mark = {0: 0, 1: 9900, -1: 99}
    gold = [
        row
        for text in json.loads((HERE / "annotated.json").read_text())
        for row in sentences(text["text"], [as_mark[c] for c in text["colours"]])
    ]
    common = [u for u, c in sorted(counts.items(), key=lambda e: -e[1]) if c >= 6 and u[0] != "<"][:COMMON_WORDS]
    vocabulary = {u: i for i, u in enumerate(SPECIAL + common)}
    print(f"{len(taught)} sentences, {len(gold)} by Claude, {len(vocabulary)} units", flush=True)

    def number(unit: str) -> int:
        if unit in NOT_WORDS:
            return vocabulary["<not>"]
        if unit in vocabulary:
            return vocabulary[unit]
        unit = rated(unit, lexicon)
        return vocabulary.get(unit, vocabulary.get(unit.split("'")[0], 0))

    # What a word would come in as if it were rare. Used now and then, so that the ratings are learned too.
    as_rare = [u if u[0] == "<" else rated(u, lexicon) for u in vocabulary]
    as_rare = torch.tensor([vocabulary[u] if u[0] == "<" else 0 for u in as_rare])

    def pack(rows, size: int):
        """Tensors of rows of about the same length."""
        rows = sorted(rows, key=lambda row: len(row[0]))
        out = []
        for i in range(0, len(rows), size):
            chosen = rows[i : i + size]
            width = len(chosen[-1][0])
            ids = torch.tensor([[number(u) for u in units] + [0] * (width - len(units)) for units, _ in chosen])
            marks = torch.tensor([marks + [0] * (width - len(marks)) for _, marks in chosen])
            scopes = torch.tensor([negated(units, lexicon) + [-1] * (width - len(units)) for units, _ in chosen])
            out.append((ids, marks, scopes, torch.tensor([len(units) for units, _ in chosen])))
        return out

    random.Random(0).shuffle(taught)
    apart, taught = taught[:20000], taught[20000:]  # to choose the best moment and the colours of the states
    groups, gold_groups, drills = pack(taught, 4096), pack(gold, 512), pack(practice(lexicon, vocabulary, 40000), 4096)

    net = Network(len(vocabulary))
    average = copy.deepcopy(net)
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 5e-3, total_steps=STEPS)
    best, best_score = None, 0.0
    for step in range(STEPS):
        ids, marks, scopes, lengths = random.choice(gold_groups if step % 6 == 0 else drills if step % 6 == 1 else groups)
        pick = torch.randint(len(ids), (BATCH,))
        width = lengths[pick].max()
        ids, marks, scopes = (v[pick][:, :width] for v in (ids, marks, scopes))
        mask = torch.arange(width)[None] < lengths[pick][:, None]
        ids = torch.where(torch.rand(ids.shape) < 0.08, as_rare[ids], ids)
        p, n = marks // 100 / 99, marks % 100 / 99
        wanted = torch.stack([(1 - p - n).clamp(min=0), p, n], -1)
        if step == WARM_STEPS:
            with torch.no_grad():
                weight = torch.tensor([counts.get(u, 1) ** 0.5 for u in vocabulary])
                net.codes.copy_(net.embedding.weight[torch.multinomial(weight, CLASSES)])
        odds, distance, first = net(ids, mask, step >= WARM_STEPS)
        loss = -(wanted[mask] * odds[mask].log_softmax(-1)).sum(-1).mean() + distance
        clear = scopes >= 0
        loss = loss + 0.3 * F.binary_cross_entropy_with_logits(first[clear], scopes[clear].float())
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), net.parameters()):
                a.lerp_(b, 0.002 if step > WARM_STEPS + 500 else 1.0)
        if step % 1000 == 999 and step > WARM_STEPS:
            tables = export(average, vocabulary, lexicon)
            score = choose_levels(tables, apart)
            if score >= best_score:
                best, best_score = tables, score
            print(f"{step + 1} loss {loss.item():.3f} F1 against the large model {score:.4f}", flush=True)
    print("the classes of the ratings are right in", choose_classes(best, lexicon))
    mended = mend(best, lexicon, taught)
    print(f"{len(mended)} words mended: {' '.join(mended[:40])}; F1 {f1(best, apart):.4f}")
    Path(path).write_text(json.dumps(best, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
