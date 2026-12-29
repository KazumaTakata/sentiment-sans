# Sentiment Sans

**文字を描きながら感情分析をするフォント**です。英語の語が、感情に応じて緑(ポジティブ)か赤(ネガティブ)に色付き、その色が前後の文字へにじんで消えていきます。JavaScript は使わず、ブラウザが文字を組むときの字形置換だけで動きます。

**[デモを試す](https://kazumatakata.github.io/sentiment-sans/demo/)** · [ダウンロード](https://github.com/KazumaTakata/sentiment-sans/releases/latest) · [English](README.md)

## 判定の仕組み

- 10,869 語と顔文字 138 個を、緑か赤にします。レビューによく出る語は Claude が −3〜3 の点を付け、残りと顔文字は VADER(人が付けた点数)を使います。点数は 8 段階で、強いほど色が前後の遠くの文字までにじみます。
- 直前の `very` などの強調語、全部大文字の語、`!` は 1 段階強くします。`not` / `n't` / `never` / `no` は色を反転して 0.74 倍に弱めます。
- 語の後ろは 1 文字ごとに 1 段階ずつ冷め、語の前には右から左へ色がにじみます。隣の文字との境目の色をそろえた COLRv1 のグラデーションで、一続きに見えます。

## ニューラルネット版

同じフォントに小さな再帰型ニューラルネットも入っていて、CSS で切り替えられます。

```css
.neural { font-feature-settings: "calt" 0, "ss01" 1; }
```

- 文を右から左、左から右の順に読む、2 値ニューロン 8 個ずつのネットワークです。状態が 256 通りずつしかないので、計算をそのまま字形の置換に書き出しています。
- 前後の語で色が変わります。`terribly boring` の `terribly` はネガティブ、`terribly funny` の `terribly` は無色です。
- Claude が 3,300 の文に印を付け、それを覚えた大きなモデルが約 24 万のレビュー文を 1 語ずつ色付けし、それを手本に学習しました。`a heart stopping` のような慣用句 5,222 件も入っています。
- `lacks` や `too long` のような、辞書にない言い回しにも反応します。大文字・`!`・`very` でにじみが強くなるのは、辞書版と同じです。
- 語ごとの正しさ(F1)は 0.76、辞書版は 0.70 です。学習に使っていない 120 文に、フォントを見ていない Claude 2 体が付けた印と比べました。Claude どうしの一致は 0.93 です。学習の材料と採点の両方に Claude が関わっています。

## はじめに(使い方)

CDN から 1 行で読み込めます。

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/KazumaTakata/sentiment-sans@v0.1.0/build/sentiment-sans.css">

<p class="sentiment-sans">I don't hate it. This is wonderful!</p>
```

自分のサイトに置くときは、[ダウンロード](https://github.com/KazumaTakata/sentiment-sans/releases/latest)した `sentiment-sans.css` と `.woff2` を同じフォルダに入れて読み込みます。ブラウザが読むのは、太さごとに約 500 KB の 1 ファイルです。クラスに `lexicon` を足すと辞書版になります。

CSS を自分で書くときは、`@font-face` の `src` に `tech(color-COLRv1)` を付けて、COLRv0 版を Safari 用に並べてください(書き方は [README.md](README.md) の「Getting started」)。

- Chrome / Edge 98 以降・Firefox 107 以降: グラデーションで表示されます。
- Safari: COLRv0 版で、色が 1 文字ずつ段階的に変わります。行ごとに文字を組むので、改行をまたいで色はにじみません。COLRv1 版を Safari に渡すと、色付きの文字が四角く塗りつぶされます。
- 色は CSS で変えられます。パレットの `0` がポジティブ、`1` がネガティブです。語は指定した色そのままで、にじみの端の数文字だけが `color` と混ざります。

  ```css
  @font-palette-values --brand {
    font-family: "Sentiment Sans";
    override-colors: 0 #0ca678, 1 #d6336c;
  }
  p { font-palette: --brand; }
  ```

  Safari 用の COLRv0 版は、にじみの端の色もパレットに持つので、その指定も要ります。`.venv/bin/python -I src/palette_css.py --brand '#0ca678' '#d6336c'` が、どのブラウザでも使える CSS を出力します。デモのカラーピッカーで色を選び、CSS をコピーすることもできます。
- `letter-spacing` を指定すると Chromium は `calt` を切ります。`font-feature-settings: "calt"` を書くと戻ります。

## 制約

- 語を見ているだけで、意味は読みません。皮肉や、直前の 1〜2 語より広い文脈は扱えません。
- Chrome と Safari は行ごとに文字を組むので、`don't` と `hate` の間で改行されると `hate` がネガティブになります。間を改行されない空白(`don't&nbsp;hate`)にすると防げます。
- 英語だけです(下の日本語版は試作)。色は見た目だけで、コピー・検索・読み上げには元の文字列が使われます。

## 日本語版(試作)

[`ja/`](ja) で、Noto Sans JP から日本語版を作れます([デモ](https://kazumatakata.github.io/sentiment-sans/demo/ja.html))。設計どおりに動くのは Safari だけです。Chrome と Firefox は漢字とひらがなを別々に組むので、`楽しくない` の「ない」が見えず、ポジティブのままになります。

## ライセンス

フォントは Geist の改変版で SIL Open Font License 1.1、日本語版は Noto Sans JP の改変版(同じライセンス)、感情の語彙は VADER(MIT)と Claude の採点、コードは MIT です。
