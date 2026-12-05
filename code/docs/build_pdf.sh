#!/usr/bin/env bash
# Build PDF versions of the Markdown documents (pandoc + xelatex).
set -euo pipefail
for md in "$@"; do
  pdf="${md%.md}.pdf"
  pandoc "$md" -o "$pdf" --pdf-engine=xelatex --toc --toc-depth=2 \
    -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" \
    -V fontsize=10pt -V geometry:margin=2cm -V colorlinks=true -V linkcolor=blue \
    -V urlcolor=blue -V toccolor=black --highlight-style=tango \
    -H header.tex
  echo "built $pdf"
done
