# Presentation slides

## Render

Requires [Quarto](https://quarto.org).

```bash
# from this folder
quarto render slides.qmd
quarto render slides-light.qmd   # light theme, same content (edit slides.qmd only)
```

Export to PDF (needs [decktape](https://github.com/astefanutti/decktape) or npx, poppler, ImageMagick and Ghostscript).
Point-cloud slides are rasterized and screenshots downsampled, so each PDF is a few MB instead of ~46 MB:

```bash
tools/export_pdf.sh slides.html slides-light.html
```
