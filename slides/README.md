# Presentation slides

## Render

Requires [Quarto](https://quarto.org).

```bash
# from this folder
quarto render slides.qmd
```

Export to PDF with [decktape](https://github.com/astefanutti/decktape) (`npm i -g decktape`):

```bash
quarto render slides.qmd
decktape reveal -s 1280x720 slides.html slides.pdf
```
