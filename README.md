# Sentiment Sans

**A font that runs sentiment analysis while it draws your text.** Good words turn green, bad words red, and the colour fades into the letters around them. No JavaScript.

**[Demo](https://kazumatakata.github.io/sentiment-sans/demo/)** · [Download](https://github.com/KazumaTakata/sentiment-sans/releases/latest) · [日本語](README.ja.md)

> [!NOTE]
> This is an experimental project. It gets words wrong, and it may change.

## Getting started

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/KazumaTakata/sentiment-sans@v0.1.0/build/sentiment-sans.css">

<p class="sentiment-sans">I don't hate it. This is wonderful!</p>
```

Or [download](https://github.com/KazumaTakata/sentiment-sans/releases/latest) `sentiment-sans.css` and the `.woff2` files, and keep them in one folder. About 500 KB per weight, 400 to 700.

### Two engines

| | CSS | |
|---|---|---|
| Neural net | `class="sentiment-sans"` or `font-feature-settings: "calt" 0, "ss01" 1` | Reads the words before and after: `terribly` is negative in `terribly boring`, plain in `terribly funny` |
| Lexicon | `class="sentiment-sans lexicon"` or `font-feature-settings: "calt"` | Looks words up, and applies a few rules |

In both, `very`, capitals and `!` make the colour reach further, and `not` flips it.

### Your own colours

Pick them in the [demo](https://kazumatakata.github.io/sentiment-sans/demo/) and copy the CSS, or print it:

```sh
.venv/bin/python -I src/palette_css.py --brand '#0ca678' '#d6336c'
```

### Browsers

Chrome and Edge 98+ and Firefox 107+ draw gradients (COLRv1). Safari needs the `-COLRv0` files, where the colour changes letter by letter. `sentiment-sans.css` picks the right ones; Safari draws the others as solid boxes.

## How it works

- **Rules.** The font has over 20,000 contextual substitutions ([`src/build.py`](src/build.py)). An empty glyph before each word looks it up, and the letters turn into coloured copies.
- **Fade.** A shaper matches each glyph against the ones it has already replaced. So each letter can take the colour of the one before it, one level weaker.
- **Lexicon.** 10,869 words and 138 emoticons, rated by Claude ([`src/ratings.json`](src/ratings.json)) or by people ([VADER](https://github.com/cjhutto/vaderSentiment)).
- **Neural net.** 8 binary neurons read right to left, then 8 more left to right. That makes 256 states each, and words fall into 128 classes, so the whole network is a few tables of substitutions ([`src/neural.json`](src/neural.json)).
- **Training.** Claude marked 3,300 texts, a large model learned from them and marked 240,000 pieces of reviews, and the small network learned from those ([`src/teach.py`](src/teach.py), [`src/train.py`](src/train.py)). Claude also wrote 5,222 phrases ([`src/phrases.tsv`](src/phrases.tsv)).

Chrome lays out 1,000 changed characters in about 5 ms.

## How good is it?

On 120 texts that were not used for training, marked by two Claudes that had not seen the font:

| | F1 | Coloured words that are right | Words with a feeling that are found |
|---|---|---|---|
| Neural net | 0.76 | 76% | 77% |
| Lexicon | 0.70 | 70% | 71% |
| One Claude against the other | 0.93 | | |

Claude helped to train it and also judged it, and 120 texts are few. On whole sentences (SST-2) the network gets 76%; [ShaperNet](https://github.com/alesha-pro/weird-silicon/tree/main/06-shaper-net), a font made for that, reports 85.8%.

## Limits

- No sarcasm, no slang, no wider context.
- The net takes the `never` in `I have never seen such a good film` for a "not".
- Chrome and Safari shape each line on its own, so a `not` at the end of a line is missed. Write `not&nbsp;good`.
- English only. The [Japanese prototype](https://kazumatakata.github.io/sentiment-sans/demo/ja.html) ([`ja/`](ja)) works only in Safari.
- The colours are only drawn. Copying, searching and screen readers get plain text.

## Build

```sh
python3 -m venv .venv && .venv/bin/pip install fonttools uharfbuzz brotli
.venv/bin/python -I src/build.py           # the fonts
.venv/bin/python -I src/check_neural.py    # does the font do what the network does?

python src/teach.py <folder with reviews>  # optional: mark reviews. Needs torch, transformers, pyarrow and src/annotated.json
python src/train.py <the same folder>      # train the network
```

## Credits and licences

- Fonts: modified from [Geist](https://github.com/vercel/geist-font), and [Noto Sans JP](https://fonts.google.com/noto/specimen/Noto+Sans+JP) for Japanese. SIL Open Font License 1.1 ([Geist](OFL.txt), [Noto](vendor/noto-sans-jp/OFL.txt)).
- Code: [MIT](LICENSE). VADER lexicon by C.J. Hutto: [MIT](vendor/vader/LICENSE.txt).
- Trained on [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) (Socher et al., 2013), [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al., 2011) and Amazon reviews, marked by a model based on [twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (CC BY 4.0). The reviews and Claude's marks on them (`src/annotated.json`) are not included, as their terms don't clearly allow it.
- Inspired by [Geist Mono Highlight](https://geist-mono-highlight.vercel.app/), [Slop Sans](https://github.com/context-dot-dev/slopsans), [Smart Fonts](https://github.com/blakecyze/smart-fonts), [Blorange](https://github.com/arihantbansal/blorange) and [ShaperNet](https://github.com/alesha-pro/weird-silicon/tree/main/06-shaper-net).
