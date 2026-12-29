"""Train the network behind the ss01 feature of Sentiment Sans JP. Writes ja/neural.json.

    python ja/train_ja.py [seed] [out.json]      (needs torch)

Japanese has no spaces, so the network reads units: the longest word of the lexicon or of PARTS at each place, or else a
single character. A word of the lexicon comes in as its score only, so that what is learned about one word holds for
all: the network learns what the text around a word does to it (楽しく|ない, 期待|し|た|のに).

As in src/train.py: 7 binary neurons read the units from right to left, 7 more from left to right, and units fall into
CLASSES learned classes. So the network is exactly a few tables, and ja/build_ja.py writes them as substitutions.
The texts are ja/train.tsv, written and marked by Claude.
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
sys.path.insert(0, str(HERE))
import words as japanese  # noqa: E402

BACK_NEURONS = NEURONS = 7
CLASSES = 48
EMBEDDING = 24
HIDDEN = 128
STEPS = 6000
BATCH = 256
MIN_COUNT = 3
SCORES = [-3, -2, -1, 1, 2, 3]
SPECIAL = ["<other>"] + [f"<{s}>" for s in SCORES]
END = "。！？!?\n"
# Units longer than one character that aren't in the lexicon, and tell something about the words around them.
PARTS = sorted(
    set(japanese.suffixes())
    | set(
        """だった でした です ます ました ている ていた けど けれど けれども のに ので から より ほど くらい だけ しか ばかり
        すぎる すぎて すぎた すぎ なら ならば たら れば とても すごく かなり 少し ちょっと もっと まだ もう 全然 まったく 全く
        あまり そんなに それほど 特に 思った 思って 思う 思わ 限ら はず つもり どころか わけ ところ 以外 以上 なし なく
        ず ずに 済んだ 済み なくなった なくなり 心配 期待 しない しなかった できない できなかった しません できません
        られない られなかった れない れなかった たく たくて たい ほしい 欲しい""".split()
    ),
    key=lambda s: (-len(s), s),
)


def tokenise(text: str, lexicon: dict[str, int], parts: set[str], longest: int) -> list[tuple[int, int, str]]:
    """(start, end, unit). A word of the lexicon wins over a part of the same length."""
    out, i = [], 0
    while i < len(text):
        for size in range(min(longest, len(text) - i), 0, -1):
            piece = text[i : i + size]
            if lexicon.get(piece):
                out.append((i, i + size, f"<{lexicon[piece]}>"))
                break
            if piece in lexicon or piece in parts or size == 1:
                out.append((i, i + size, piece))
                break
        i = out[-1][1]
    return out


def read(path: Path, lexicon, parts, longest) -> list[tuple[str, list, list[int]]]:
    """(text, units, sign of each unit) for each sentence."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text, _, marks = line.partition("\t")
        signs, at = [0] * len(text), 0
        for mark in marks.split():
            word, _, sign = mark.rpartition(":")
            start = text.find(word, at)
            start = text.find(word) if start < 0 else start
            if start < 0 or sign not in "+-":
                continue
            at = start + len(word)
            signs[start:at] = [1 if sign == "+" else -1] * len(word)
        units = tokenise(text, lexicon, parts, longest)
        start = 0
        for i, (_, _, unit) in enumerate(units + [(0, 0, "。")]):
            if unit in END:  # a new sentence starts afresh
                part = units[start:i]
                if part:
                    whole = [sum(signs[a:b]) for a, b, _ in part]
                    out.append((text, part, [(s > 0) - (s < 0) for s in whole]))
                start = i + 1
    return out


def made_up(vocabulary, train, lexicon, parts, longest, count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Neutral text, a word with a feeling, half of the time a negation after it, and neutral text again.

    There are far more ways to negate than the marked texts have.
    """
    plain = []  # runs without any feeling
    for _, units, signs in train:
        run_ = []
        for (*_, u), sign in zip(units, signs):
            if sign or u.startswith("<"):
                plain.append(run_)
                run_ = []
            else:
                run_.append(u)
        plain.append(run_)
    plain = [r for r in plain if r]
    endings = [[u for *_, u in tokenise(s, lexicon, parts, longest)] for s in japanese.suffixes()]
    out = []
    for _ in range(count):
        units, signs = [], []
        for _ in range(random.choice([1, 1, 2])):
            before = random.choice(plain)[-random.randint(1, 8) :]
            value = random.choice(SCORES)
            sign = 1 if value > 0 else -1
            ending = random.choice(endings) if random.random() < 0.5 else []
            colour = -sign if ending else sign
            units += before + [f"<{value}>"] + ending
            signs += [0] * len(before) + [colour] * (1 + len(ending))
        after = random.choice(plain)[: random.randint(0, 6)]
        units, signs = units + after, signs + [0] * len(after)
        out.append((torch.tensor([vocabulary.get(u, 0) for u in units]), torch.tensor(signs)))
    return out


class Network(nn.Module):
    def __init__(self, units: int):
        super().__init__()
        self.embedding = nn.Embedding(units, EMBEDDING)
        nn.init.normal_(self.embedding.weight, std=0.3)
        self.codes = nn.Parameter(torch.randn(CLASSES, EMBEDDING) * 0.3)
        self.back = nn.Sequential(nn.Linear(BACK_NEURONS + EMBEDDING, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, BACK_NEURONS))
        self.step = nn.Sequential(nn.Linear(NEURONS + BACK_NEURONS, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, NEURONS))
        self.readout = nn.Linear(NEURONS, 3)

    def classes(self, ids):
        return torch.cdist(self.embedding(ids), self.codes).argmin(-1)

    def advance(self, cell, state, given, quantise=True):
        z = torch.tanh(cell(torch.cat([state, given], -1)))
        return z + (torch.where(z >= 0, 1.0, -1.0) - z).detach() if quantise else z

    def forward(self, ids, mask, quantise):
        e, loss = self.embedding(ids), 0.0
        if quantise:
            flat = e.reshape(-1, EMBEDDING)
            code = self.codes[torch.cdist(flat, self.codes).argmin(-1)].reshape(e.shape)
            loss = F.mse_loss(code, e.detach()) + 0.25 * F.mse_loss(e, code.detach())
            e = e + (code - e).detach()
        m = e.new_full((len(ids), BACK_NEURONS), -1.0)
        following = []
        for t in reversed(range(ids.shape[1])):
            m = torch.where(mask[:, t, None], self.advance(self.back, m, e[:, t], quantise), m)
            following.append(m)
        h = e.new_full((len(ids), NEURONS), -1.0)
        out = []
        for m in reversed(following):
            h = self.advance(self.step, h, m, quantise)
            out.append(self.readout(h))
        return torch.stack(out, 1), loss


def all_states(neurons: int) -> torch.Tensor:
    return torch.tensor([[1.0 if s >> i & 1 else -1.0 for i in range(neurons)] for s in range(2**neurons)])


def export(net: Network, vocabulary: dict[str, int]) -> dict:
    def table(cell, states, inputs):
        pairs = (states.repeat_interleave(len(inputs), 0), inputs.repeat(len(states), 1))
        bits = (net.advance(cell, *pairs) > 0).long()
        return (bits * 2 ** torch.arange(states.shape[1])).sum(-1).reshape(len(states), len(inputs)).tolist()

    with torch.no_grad():
        states = all_states(NEURONS)
        odds = net.readout(states).softmax(-1)
        signs = [[0, 1, -1][i] for i in odds.argmax(-1).tolist()]
        # Two characters of glow for what the network is sure of, one for the rest.
        levels = [s * (2 if p > 0.8 else 1) for s, p in zip(signs, odds.max(-1).values.tolist())]
        classes = net.classes(torch.arange(len(vocabulary))).tolist()
        return {
            "units": {u: classes[i] for u, i in vocabulary.items()},
            "parts": PARTS,
            "ends": END,
            "back": table(net.back, states, net.codes),
            "next": table(net.step, states, states),
            "levels": levels,
        }


def run(tables: dict, units: list[str]) -> list[int]:
    m, following = 0, []
    for unit in reversed(units):
        m = tables["back"][m][tables["units"].get(unit, tables["units"]["<other>"])]
        following.append(m)
    h, out = 0, []
    for m in reversed(following):
        h = tables["next"][h][m]
        out.append(tables["levels"][h])
    return out


def score(tables: dict, rows) -> float:
    """F1 of the coloured units."""
    right = given = wanted = 0
    for _, units, signs in rows:
        for y, sign in zip(run(tables, [u for *_, u in units]), signs):
            given += y != 0
            wanted += sign != 0
            right += y * sign > 0
    return 2 * right / max(1, given + wanted)


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(2)
    lexicon = japanese.load()
    parts = set(PARTS)
    longest = max(map(len, [*lexicon, *parts]))
    rows = read(HERE / "train.tsv", lexicon, parts, longest)
    texts = sorted({r[0] for r in rows})
    random.Random(0).shuffle(texts)
    kept = set(texts[: len(texts) // 8])  # to choose the best moment of the training
    dev, train = [r for r in rows if r[0] in kept], [r for r in rows if r[0] not in kept]
    bench = read(HERE / "bench.tsv", lexicon, parts, longest)
    counts: dict[str, int] = {}
    for _, units, _ in train:
        for *_, u in units:
            counts[u] = counts.get(u, 0) + 1
    for suffix in japanese.suffixes():
        for *_, u in tokenise(suffix, lexicon, parts, longest):
            counts[u] = counts.get(u, 0) + MIN_COUNT
    vocabulary = {u: i for i, u in enumerate(SPECIAL + sorted(u for u, c in counts.items() if c >= MIN_COUNT and u not in SPECIAL))}
    mirror = torch.arange(len(vocabulary))
    for s in SCORES:
        mirror[vocabulary[f"<{s}>"]] = vocabulary[f"<{-s}>"]
    data = [(torch.tensor([vocabulary.get(u, 0) for *_, u in units]), torch.tensor(signs)) for _, units, signs in train]
    extra = made_up(vocabulary, train, lexicon, parts, longest, 20_000)
    print(f"texts {len(data)}, units {len(vocabulary)}")

    net = Network(len(vocabulary))
    average = copy.deepcopy(net)
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 6e-3, total_steps=STEPS)
    best, best_score, warm = None, 0.0, STEPS // 5
    for step in range(STEPS):
        some = random.choices(data, k=BATCH // 2) + random.choices(extra, k=BATCH // 2)
        ids = nn.utils.rnn.pad_sequence([d[0] for d in some], batch_first=True)
        signs = nn.utils.rnn.pad_sequence([d[1] for d in some], batch_first=True)
        mask = torch.arange(ids.shape[1])[None] < torch.tensor([len(d[0]) for d in some])[:, None]
        # The same text with every feeling turned around, so that it learns the text around words, not their signs.
        turn = (torch.rand(len(ids)) < 0.3)[:, None]
        ids, signs = torch.where(turn, mirror[ids], ids), torch.where(turn, -signs, signs)
        scored = (ids >= 1) & (ids <= len(SCORES))
        ids = ids.masked_fill((torch.rand(ids.shape) < 0.1) & ~scored, 0)
        if step == warm:
            with torch.no_grad():
                net.codes.copy_(net.embedding.weight[torch.randperm(len(vocabulary))[:CLASSES]])
                net.codes[: len(SPECIAL)] = net.embedding.weight[: len(SPECIAL)]
        y, vq = net(ids, mask, step >= warm)
        loss = F.cross_entropy(y[mask], signs[mask] % 3, label_smoothing=0.05) + vq
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), net.parameters()):
                a.lerp_(b, 0.005 if step > warm + 500 else 1.0)
        if step % 500 == 499 and step > warm:
            tables = export(average, vocabulary)
            now = score(tables, dev)
            if now >= best_score:
                best, best_score = tables, now
            print(f"{step + 1} loss {loss.item():.3f} dev {now:.4f} bench {score(tables, bench):.4f}", flush=True)
    print(f"dev {best_score:.4f} bench {score(best, bench):.4f} test {score(best, read(HERE / 'test.tsv', lexicon, parts, longest)):.4f}")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "neural.json"
    out.write_text(json.dumps(best, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
