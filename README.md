# Sentiment Sans

**A font that runs sentiment analysis while it draws your text.** Words light up green or red by how they feel, and the colour glows into the letters around them. No JavaScript, no WebAssembly: everything happens in the browser's text shaper, as a side effect of laying out the text.

**[Try the demo](https://kazumatakata.github.io/sentiment-sans/demo/)** · [Download](https://github.com/KazumaTakata/sentiment-sans/releases/latest) · [日本語](README.ja.md)

## What it understands

| Text | Colour |
|---|---|
| `good` | a word from the lexicon: green = positive, red = negative, with 8 levels of glow (a level is how many letters it reaches) |
| `very good` | intensifiers (`very`, `really`, `so`, `extremely`, …) add a level |
| `GOOD` | capitals add a level |
| `good!` / `good!!` | each `!` adds a level, up to two |
| `not good` / `isn't bad` | negation (`not`, `n't`, `never`, `no`) flips the sign and softens it ×0.74 |

The word itself is always the plain colour. After it, the glow drops one level per letter; before it, it rises. Only its last letters mix with the text colour, so colours stay clean. Neighbouring letters meet at the same colour, so the glow reads as one gradient.

## Getting started

One line, from a CDN:

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/KazumaTakata/sentiment-sans@v0.1.0/build/sentiment-sans.css">

<p class="sentiment-sans">I don't hate it. This is wonderful!</p>
```

Or [download the fonts](https://github.com/KazumaTakata/sentiment-sans/releases/latest), put `sentiment-sans.css` and the `.woff2` files in one folder of your site, and link to that. A browser loads one file of about 500 KB per weight. Add `lexicon` to the class for the lexicon instead of the neural net.

Or write the CSS yourself:

```css
@font-face {
  font-family: "Sentiment Sans";
  font-weight: 400;
  src: url("SentimentSans-Regular.woff2") format("woff2") tech(color-COLRv1),
       url("SentimentSans-Regular-COLRv0.woff2") format("woff2"); /* Safari */
}
@font-palette-values --sentiment-dark {
  font-family: "Sentiment Sans";
  base-palette: 1;               /* palette 0: light backgrounds, palette 1: dark */
}
p {
  font-family: "Sentiment Sans";
  font-feature-settings: "calt"; /* the colours live in calt; this keeps it on with letter-spacing */
}
@media (prefers-color-scheme: dark) {
  p { font-palette: --sentiment-dark; }
}
```

Four weights: Regular, Medium, SemiBold, Bold. The colours fade into your CSS `color`, whatever it is.

### Lexicon or neural net

The same file holds a second engine, a small recurrent neural network. Switch in CSS:

```css
.neural { font-feature-settings: "calt" 0, "ss01" 1; }
```

It reads in both directions, so a word can change with what comes before and after it: `terribly` is negative in `terribly boring` and plain in `terribly funny`, and `dull` is positive in `never a dull moment`. It has learned from reviews of films and products. How far a word glows comes from its rating, and capitals, `!` and `very` add to it, as with the lexicon.

### Your own colours

The palette has two entries, `0` positive and `1` negative. The built-in colours have a contrast of at least 4.5:1 with a white or a dark page. Override them in CSS:

```css
@font-palette-values --brand {
  font-family: "Sentiment Sans";
  override-colors: 0 #0ca678, 1 #d6336c;
}
p { font-palette: --brand; }
```

Gradients follow by themselves in Chrome, Edge and Firefox. The COLRv0 fonts that Safari gets have extra entries for the end of the glow (2–4 positive, 5–7 negative), so for Safari list them all. Pick the colours in the [demo](demo/index.html) and copy the CSS, or print the same rule, which works in every browser:

```sh
.venv/bin/python -I src/palette_css.py --brand '#0ca678' '#d6336c'
```

`override-colors` takes no `var()`; to switch colours, define several palettes and switch `font-palette`.

### Browsers

| Browser | What you get |
|---|---|
| Chrome / Edge 98+, Firefox 107+ | COLRv1 gradients |
| Safari | the `-COLRv0` files: the glow steps from letter to letter instead of fading. Safari shapes each line on its own, so the glow doesn't cross a line break |

Don't give Safari the COLRv1 files: it draws their coloured letters as solid boxes. `tech(color-COLRv1)` in `src` takes care of that.

## How it works

1. **Lexicon.** 10,869 words and 138 emoticons. Claude rated the common words of reviews from −3 to 3 ([`src/ratings.json`](src/ratings.json)). The rest, and the emoticons, are from [VADER](https://github.com/cjhutto/vaderSentiment), where ten people scored each from −4 to 4. A stronger score is a higher level, 1…8. Words that change sign with the text around them are left out.
2. **Coloured copies.** Every printable ASCII character (and curly quotes, dashes, ellipsis) gets 48 copies: solid, fading down and fading up, × 8 levels × positive / negative. They are composite glyphs that point at the original outline, so they cost a few bytes each.
3. **Rules, not code.** The `calt` feature holds over 20,000 contextual substitution rules ([`src/build.py`](src/build.py)), in this order:
   - `mark_*`: every word gets an empty glyph before it, one per first letter, and one after it.
   - `lexicon_*`, `paint`: a word in the lexicon, in any case, turns the glyph before it into one that stands for its colour. The letters take that colour one by one, and the empty glyphs go away.
   - `exclaim`: `!` after a word raises it, right to left (`rsub`).
   - `shout`: a word whose first two letters are capitals goes up a level.
   - `boost`, `negate`: the word before decides, and the change is handed on to the rest of the word.
   - `fade`: after a word, each plain glyph becomes a "fading down" copy one level below the glyph before it.
   - `lead_in`: the same before a word, right to left (`rsub`).
4. **State in glyphs.** HarfBuzz and CoreText match each rule against glyphs that earlier positions have already replaced, so the previous glyph's colour works like a variable. That is how a handful of rules carry the glow across any number of letters.
5. **Gradients.** COLRv1 `PaintLinearGradient` across each glyph's advance: a "fading down" copy at level k runs from colour k to colour k−1, and the next glyph starts at k−1. The gradient line runs from the palette colour to the text colour (palette index 0xFFFF), extended past the glyph so that each letter shows its own part of the fade. So the whole font needs only two palette colours, and they blend into any text colour.

## The neural net

- **Network** ([`src/train.py`](src/train.py)): 8 binary neurons read the text right to left, and sum up each word and what follows it. 8 more read that left to right, and say whether the word is positive, negative or plain, here. One of them is told to remember a "not" until the word that it turns. `isn't`, `wouldn't` and the rest come in as the same word.
- **Teacher** ([`src/teach.py`](src/teach.py)): Claude marked the words with a feeling in 3,300 texts. A large model learned from them, and marked 240,000 sentences and fragments of reviews, which the small network learns from. None of the large model is in the font.
- **Phrases** ([`src/phrases.tsv`](src/phrases.tsv)): 5,222 phrases by Claude, such as `a heart stopping`, say what one of their words means there.
- **In the font**: 8 binary neurons have 256 states, and words are quantised to 128 classes. So the network is exactly a few tables ([`src/neural.json`](src/neural.json)): word → class, 256 × 128 states right to left, 256 × 256 left to right, state → colour. Each is a set of substitutions, the first direction with `rsub`. The states are empty glyphs before the words, so letters need no copy per state. They skip the letters, and end with the sentence.
- **Exact**: [`src/check_neural.py`](src/check_neural.py) compares the font, shaped with HarfBuzz, with the tables. All of 5,000 random texts match, in each weight, and 2,677 sentences of SST-2.
- **Fast**: Chrome lays out a changed text of 1,000 characters in about 5 ms, with either engine.

### How good is it?

Two Claudes that had not seen the font marked the words with a feeling in 120 texts, half everyday sentences, half film reviews. The texts were not used for training, and the network was chosen by how well it agrees with the large model. A word counts as right if it has a colour, and the right one:

| | F1 | coloured words that are right | words with a feeling that are found |
|---|---|---|---|
| Neural net | 0.76 | 76% | 77% |
| Lexicon | 0.70 | 70% | 71% |
| Two Claudes, with each other | 0.93 | | |

These are 120 texts, so differences of a few points mean little. Claude is on both sides here: it wrote ratings and training texts, and it judged. With "not" in forms that are not in the training sentences (`I wouldn't say it was good`), 99% of 240 words get the turned colour. As a classifier of whole sentences (is the sum of the colours positive?) the network gets 76% of the SST-2 test set; [ShaperNet](https://github.com/alesha-pro/weird-silicon/tree/main/06-shaper-net), which is built for that, reports 85.8%.

## Japanese (prototype)

[`ja/`](ja) builds Sentiment Sans JP from Noto Sans JP, with both engines ([demo](https://kazumatakata.github.io/sentiment-sans/demo/ja.html)). For now it works as designed only in Safari: Chrome and Firefox shape kanji and hiragana separately, so there a rule can't see across them (`楽しくない` stays positive).

## Build

```sh
python3 -m venv .venv && .venv/bin/pip install fonttools uharfbuzz brotli
.venv/bin/python -I src/build.py            # build/SentimentSans-{Regular,Medium,SemiBold,Bold}[-COLRv0].{ttf,woff2}
.venv/bin/python -I src/check_shaping.py    # shapes sample sentences with HarfBuzz and prints each letter's colour state
.venv/bin/python -I -m http.server 8765 --bind 127.0.0.1   # then open http://127.0.0.1:8765/demo/

.venv/bin/python -I src/check_neural.py     # is the network in the font the one in src/neural.json?

python src/teach.py <folder with reviews>   # optional: let a large model mark reviews. Needs torch, transformers, pyarrow, and your own src/annotated.json
python src/train.py <the same folder>       # then train the network on them
```

## Limits

- It reads words, not meaning: sarcasm, slang and context beyond the previous word or two are out of reach (`Honestly?` comes out positive, `sick beat` negative). For whole-sentence classification inside a font, see [ShaperNet](https://github.com/alesha-pro/weird-silicon/tree/main/06-shaper-net).
- Chrome and Safari shape a new line on its own. If a line breaks between `don't` and `hate`, the `don't` can't be seen and `hate` comes out negative. Put a no-break space (`don't&nbsp;hate`) between them; the font treats it like a space. (Firefox shapes a text apart at no-break spaces if it has no other space; there use `white-space: nowrap`.)
- The neural net has learned from reviews, and has their quirks. It takes `never` for a "not" in `I have never seen such a good film`, so `good` comes out negative. Chrome and Safari shape each line on its own, so there it only sees its own line, and a colour can change when the text wraps differently.
- English only, apart from the Japanese prototype. The colours are only drawn: copying, searching and screen readers get the plain text.
- Geist's ligatures and stylistic sets are gone (GSUB is rebuilt); its kerning is kept and extended to the coloured copies.

## Credits and licences

- Fonts: a modified version of [Geist](https://github.com/vercel/geist-font), under the [SIL Open Font License 1.1](OFL.txt).
- Sentiment data: the [VADER](https://github.com/cjhutto/vaderSentiment) lexicon by C.J. Hutto, [MIT License](vendor/vader/LICENSE.txt), and ratings, phrases and marks by Claude.
- The Japanese prototype: a modified version of [Noto Sans JP](https://fonts.google.com/noto/specimen/Noto+Sans+JP), under the [SIL Open Font License 1.1](vendor/noto-sans-jp/OFL.txt).
- The network was trained on [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) (Socher et al., 2013), [IMDb reviews](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al., 2011) and Amazon reviews, marked by a model that starts from [twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (CC BY 4.0). The reviews, Claude's marks on them (`src/annotated.json`) and the model are not in this repository, because the terms of the reviews don't clearly allow passing them on.
- Code: [MIT License](LICENSE).
- Inspired by [Geist Mono Highlight](https://geist-mono-highlight.vercel.app/), [Slop Sans](https://github.com/context-dot-dev/slopsans), [Smart Fonts](https://github.com/blakecyze/smart-fonts), [Blorange](https://github.com/arihantbansal/blorange) and [ShaperNet](https://github.com/alesha-pro/weird-silicon/tree/main/06-shaper-net).
