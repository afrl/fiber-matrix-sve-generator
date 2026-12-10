# Offline And GitHub Pages Documentation

Published documentation for this repository is hosted on AFRL GitHub Pages:

https://afrl.github.io/fiber-matrix-sve-generator/

Source repository: https://github.com/afrl/fiber-matrix-sve-generator

`build_docs.py` supports both a live preview server and a static offline build.

## Live Preview

```bash
python build_docs.py --serve
```

Open `http://127.0.0.1:8000` in a browser.

## Static Offline Build

```bash
python build_docs.py --offline
```

This creates a static site in the `site/` directory. The generated HTML uses
relative links, so it can be opened locally from:

```text
site/index.html
```

The same `site/` directory is also deployed to GitHub Pages.

## GitHub Pages Deployment

Pushes to `main` automatically build and deploy the MkDocs site to
`https://afrl.github.io/fiber-matrix-sve-generator/` via the GitHub Actions
workflow at `.github/workflows/docs.yml`.

You can also deploy manually with:

```bash
python build_docs.py --offline
python -m mkdocs gh-deploy
```
