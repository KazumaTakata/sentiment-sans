"""Zip the English fonts, their CSS, an example page and the licences for a release.

    python src/package.py 0.1.0      writes build/sentiment-sans-0.1.0.zip
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ("Regular", "Medium", "SemiBold", "Bold")
EXAMPLE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Sentiment Sans example</title>
<link rel="stylesheet" href="sentiment-sans.css">
<p class="sentiment-sans" style="font-size: 40px">I don't hate it. This is wonderful!</p>
</html>
"""


def main() -> None:
    name = f"sentiment-sans-{sys.argv[1]}"
    target = ROOT / f"build/{name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "build/sentiment-sans.css", f"{name}/sentiment-sans.css")
        archive.writestr(f"{name}/example.html", EXAMPLE)
        archive.write(ROOT / "OFL.txt", f"{name}/OFL.txt")
        archive.write(ROOT / "vendor/vader/LICENSE.txt", f"{name}/VADER-LICENSE.txt")
        for weight in WEIGHTS:
            for version in ("", "-COLRv0"):
                font = f"SentimentSans-{weight}{version}"
                archive.write(ROOT / f"build/{font}.woff2", f"{name}/{font}.woff2")
                archive.write(ROOT / f"build/{font}.ttf", f"{name}/ttf/{font}.ttf")
    print(target.relative_to(ROOT), f"{target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
