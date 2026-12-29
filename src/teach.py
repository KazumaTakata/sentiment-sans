"""Let a large model colour sentences and fragments of reviews word by word, for src/train.py to learn from.

    python src/teach.py <folder with the data and the model> [how many texts]      (needs torch, transformers, pyarrow)

The folder holds SST-2 (train.parquet), IMDb (imdb-*.parquet), Amazon reviews (amazon.parquet), and in teacher3 the
model cardiffnlp/twitter-roberta-base-sentiment-latest (CC BY 4.0). It first learns to mark words from
src/annotated.json, texts marked by Claude: [{"text": ..., "colours": [-1, 0 or 1 per word]}]. That file is not in the repository,
as it holds sentences of the reviews. Then it marks the reviews, and writes marked.tsv: for each text, a number
per word, 100 x positive + negative (0 to 99 each). The model is only used here: none of it is in the font.
"""

import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
LEXICON = HERE.parent / "vendor/vader/vader_lexicon.txt"
WORD = re.compile(r"(?<![a-z0-9'])[a-z]+(?:'[a-z]+)*(?![0-9])")
MAX_WORDS = 24
EPOCHS = 4
BATCH = 32
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def collect(reviews: list[str], rated: set[str], count: int) -> list[str]:
    rng = random.Random(0)
    rng.shuffle(reviews)
    texts: dict[str, None] = {}
    for review in reviews:
        for sentence in re.split(r"(?<=[.!?])\s+|<br />|[;:()\"]", review):
            words = sentence.strip(" .,!?-*").split()
            if len(words) < 2:
                continue
            if len(words) <= MAX_WORDS:
                texts[" ".join(words)] = None
            size = rng.randint(2, 9)
            if len(words) > size:
                start = rng.randrange(len(words) - size)
                texts[" ".join(words[start : start + size]).strip(" .,!?-*")] = None
            # A few words around one with a feeling: where context matters most.
            places = [i for i, w in enumerate(words) if w.lower().strip(".,!?") in rated]
            if places:
                size, place = rng.randint(2, 4), rng.choice(places)
                start = max(0, place - rng.randrange(size))
                texts[" ".join(words[start : start + size]).strip(" .,!?-*")] = None
        if len(texts) >= count:
            break
    return list(texts)[:count]


def tidy(text: str) -> str:
    """SST-2 comes in pieces: "is n't good , though" becomes "isn't good, though"."""
    text = re.sub(r"-[lr]rb-|``|''", "", re.sub(r" (n't|'[a-z]+)\b", r"\1", text))
    return " ".join(re.sub(r"\s+([.,!?;:])", r"\1", text).split())


def first_tokens(text: str, offsets) -> list[int | None]:
    """The first token of each word: the one that carries its mark."""
    starts = {m.start(): i for i, m in enumerate(WORD.finditer(text.lower()))}
    out: list[int | None] = [None] * len(starts)
    for token, (a, b) in enumerate(offsets):
        while a < b and text[a] == " ":
            a += 1
        if a < b and a in starts and out[starts[a]] is None:
            out[starts[a]] = token
    return out


def learn(folder: Path):
    """The model, taught to tell for each word whether it is plain (0), positive (1) or negative (2), here."""
    texts = [(t["text"], t["colours"]) for t in json.loads((HERE / "annotated.json").read_text())]
    texts = [t for t in texts if len(WORD.findall(t[0].lower())) == len(t[1])]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForTokenClassification.from_pretrained(folder, num_labels=3, ignore_mismatched_sizes=True).to(DEVICE)
    steps = len(texts) // BATCH * EPOCHS
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-5, total_steps=steps + 1, pct_start=0.1)
    model.train()
    for epoch in range(EPOCHS):
        random.shuffle(texts)
        for i in range(0, len(texts) - BATCH + 1, BATCH):
            chosen = texts[i : i + BATCH]
            inputs = tokenizer([t for t, _ in chosen], padding=True, return_tensors="pt", return_offsets_mapping=True)
            offsets = inputs.pop("offset_mapping").tolist()
            wanted = torch.full(inputs["input_ids"].shape, -100)
            for row, (text, colours) in enumerate(chosen):
                for token, colour in zip(first_tokens(text, offsets[row]), colours):
                    if token is not None and colour is not None:
                        wanted[row, token] = colour % 3
            odds = model(**inputs.to(DEVICE)).logits.float()
            loss = F.cross_entropy(odds.reshape(-1, 3), wanted.reshape(-1).to(DEVICE), label_smoothing=0.05)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        print(f"epoch {epoch + 1} loss {loss.item():.3f}", flush=True)
    return tokenizer, model.eval()


def main() -> None:
    folder = Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 260_000
    random.seed(0)
    torch.manual_seed(0)
    rated = {line.split("\t")[0] for line in LEXICON.read_text(encoding="utf-8").splitlines()}
    imdb = [r for f in sorted(folder.glob("imdb-*.parquet")) for r in pq.read_table(f)["text"].to_pylist()]
    texts = pq.read_table(folder / "train.parquet")["sentence"].to_pylist()
    texts += collect(imdb, rated, count) + collect(pq.read_table(folder / "amazon.parquet")["content"].to_pylist(), rated, count)
    known = {t["text"].lower() for t in json.loads((HERE / "words.json").read_text())}  # those only measure
    texts = list(dict.fromkeys(tidy(t) for t in texts))
    texts = [t for t in texts if t.isascii() and 3 <= len(WORD.findall(t.lower())) <= MAX_WORDS and t.lower() not in known]
    random.shuffle(texts)
    texts = sorted(texts[:count], key=len)

    tokenizer, model = learn(folder / "teacher3")
    with open(folder / "marked.tsv", "w", encoding="utf-8") as out, torch.inference_mode():
        for i in range(0, len(texts), 384):
            chosen = texts[i : i + 384]
            inputs = tokenizer(chosen, padding=True, return_tensors="pt", return_offsets_mapping=True)
            offsets = inputs.pop("offset_mapping").tolist()
            odds = (model(**inputs.to(DEVICE)).logits.float().softmax(-1) * 99).round().int().cpu().tolist()
            for text, row, spans in zip(chosen, odds, offsets):
                marks = [0 if t is None else row[t][1] * 100 + row[t][2] for t in first_tokens(text, spans)]
                out.write(" ".join(map(str, marks)) + f"\t{text}\n")
            if i // 384 % 100 == 0:
                print(i, "of", len(texts), flush=True)


if __name__ == "__main__":
    main()
