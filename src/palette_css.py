"""Print the CSS that gives Sentiment Sans your own two colours.

.venv/bin/python -I src/palette_css.py --brand '#0ca678' '#c2255c'

Chrome, Edge and Firefox only need entries 0 and 1. The rest are for the COLRv0 fonts that Safari gets,
where the tail of the glow has palette entries of its own: the same colour, less opaque. The other browsers ignore them.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build import FAMILY, SIGNS, colrv0_palette


def palette_css(name: str, positive: str, negative: str) -> str:
    colours = dict(zip(SIGNS, (positive, negative)))
    parts = [
        f"{index} {colours[sign]}" + ("" if opacity == 1 else f"{round(opacity * 255):02x}")
        for index, (sign, opacity) in enumerate(colrv0_palette())
    ]
    per_sign = (len(parts) - 2) // 2
    lines = [parts[:2], parts[2 : 2 + per_sign], parts[2 + per_sign :]]
    body = ",\n    ".join(", ".join(line) for line in lines)
    return f'@font-palette-values {name} {{\n  font-family: "{FAMILY}";\n  override-colors:\n    {body};\n}}'


if __name__ == "__main__":
    if (
        len(sys.argv) != 4
        or not sys.argv[1].startswith("--")
        or not all(re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in sys.argv[2:])
    ):
        sys.exit("usage: palette_css.py --name '#positive' '#negative'   (colours as #rrggbb)")
    print(palette_css(*sys.argv[1:]))
