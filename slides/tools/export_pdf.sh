#!/usr/bin/env bash
# Exports a rendered deck to a small PDF.
#
#   slides/tools/export_pdf.sh slides.html [slides-light.html ...]   (run from slides/)
#
# decktape prints the deck as vectors, so a slide with a point-cloud SVG becomes tens of thousands
# of circles (10+ MB a page). Those pages are rasterized to JPEG; the rest keep selectable text.
# Then Ghostscript downsamples the embedded screenshots. Needs decktape (or npx), poppler, ImageMagick, gs.
# CHROME_PATH: Chrome for decktape, if puppeteer's own download is not wanted.
set -euo pipefail

HEAVY=$((1500 * 1024)) # a page bigger than this, in bytes, gets rasterized
DPI=192                # 1280x720 px slide = 960x540 pt, so 192 dpi gives a 2560x1440 image

decktape() {
  if type -P decktape >/dev/null; then command decktape "$@"
  else PUPPETEER_SKIP_DOWNLOAD=1 npx -y decktape "$@"; fi
}

for html in "$@"; do
  pdf="${html%.html}.pdf"
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT

  decktape reveal ${CHROME_PATH:+--chrome-path "$CHROME_PATH"} -s 1280x720 "$html" "$tmp/full.pdf" >/dev/null
  pages=$(pdfinfo "$tmp/full.pdf" | awk '/^Pages:/{print $2}')

  parts=()
  for i in $(seq 1 "$pages"); do
    page="$tmp/p$(printf %03d "$i").pdf"
    gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -dFirstPage="$i" -dLastPage="$i" -sOutputFile="$page" "$tmp/full.pdf"
    if [ "$(stat -c %s "$page")" -gt "$HEAVY" ]; then
      pdftoppm -r "$DPI" -jpeg -jpegopt quality=88 -singlefile "$page" "${page%.pdf}"
      convert "${page%.pdf}.jpg" -units PixelsPerInch -density "$DPI" "$page"
      echo "  page $i rasterized"
    fi
    parts+=("$page")
  done

  gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -dCompatibilityLevel=1.6 -dPDFSETTINGS=/ebook \
    -dColorImageResolution=200 -dGrayImageResolution=200 -sOutputFile="$pdf" "${parts[@]}"
  [ "$(pdfinfo "$pdf" | awk '/^Pages:/{print $2}')" -eq "$pages" ] || { echo "page count changed in $pdf" >&2; exit 1; }
  echo "$pdf: $pages pages, $(du -h "$pdf" | cut -f1)"
  rm -rf "$tmp"
done
