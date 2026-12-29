# Sentiment Sans

**文字を描きながら感情分析をするフォント**です。英語のよい言葉は緑、悪い言葉は赤になり、色が前後の文字へにじみます。JavaScript は使いません。

**[デモ](https://kazumatakata.github.io/sentiment-sans/demo/)** · [ダウンロード](https://github.com/KazumaTakata/sentiment-sans/releases/latest) · [English](README.md)

> [!NOTE]
> 実験的なプロジェクトです。判定を間違えることがあり、仕様も変わることがあります。

## 使い方

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/KazumaTakata/sentiment-sans@v0.1.0/build/sentiment-sans.css">

<p class="sentiment-sans">I don't hate it. This is wonderful!</p>
```

自分のサイトに置くときは、[ダウンロード](https://github.com/KazumaTakata/sentiment-sans/releases/latest)した `sentiment-sans.css` と `.woff2` を同じフォルダに入れます。太さは 400〜700 で、1 つ約 500 KB です。

- **判定**: 既定はニューラルネットです。`class="sentiment-sans lexicon"` で辞書に変わります。
- **色**: [デモ](https://kazumatakata.github.io/sentiment-sans/demo/)で選び、CSS をコピーします。
- **ブラウザ**: Chrome・Edge 98 以降と Firefox 107 以降はグラデーション、Safari は 1 文字ごとの色になります。

## 仕組み

- 字形を置き換える規則だけで動きます。各語の前に置いた空の字形が語を調べ、文字を色付きのものに替えます。
- 辞書は 10,869 語です。Claude か人([VADER](https://github.com/cjhutto/vaderSentiment))が点を付けました。
- ニューラルネットは 2 値ニューロン 8 個ずつで、文を両方向に読みます。状態が 256 通りなので、計算をそのまま置き換えの表にできます。
- `very`・大文字・`!` は色を遠くまで広げ、`not` は反転させます。

語ごとの正しさ(F1)は、ニューラルネット 0.76、辞書 0.70 です。学習に使っていない 120 文を、Claude 2 体の印と比べました。学習にも採点にも Claude が関わっています。

## 制約

- 皮肉や広い文脈は読めません。
- Chrome と Safari では、行末の `not` が次の行に効きません。`not&nbsp;good` と書くと防げます。
- 英語用です。[日本語版](https://kazumatakata.github.io/sentiment-sans/demo/ja.html)は試作で、英語版より精度が落ち、Safari だけで動きます。

## ライセンス

フォントは SIL Open Font License 1.1(Geist と Noto Sans JP の改変版)、コードと VADER は MIT です。学習元は [README.md](README.md#credits-and-licences) にあります。
