# Style encoder

The shared encoder the page and the package use. How it was trained and measured: [bench/style.md](../../bench/style.md), and on photographs and websites [bench/photos.md](../../bench/photos.md).

- `encoder.json`: a depthwise-separable convolutional encoder (`font-sep96-192-288-384-384-v7`), its weights at 6 bits, 0.34 MB gzipped, with a 64-number unit vector for output and no font labels. Small heads in the same file (weight, italic, script, Google category and fine class) are read with `readHeads`. SHA-256 `c2ee11f8b54f213933a7462c3851c3b8648eb1e10c91094e39b8d9f9888eacbe`.
- `google-fonts.json`: every face of the 2,014 Google Fonts families (8,186 faces) as 57,624 rows of 4-bit numbers: lowercase, capitals, a cover line, digits and each other script, drawn by Chromium at 16, 24 and 48 pixels, and last the 14,921 rows learned from development websites and forum threads. Faces carry a style name, weight, script coverage, a level of use and, on default faces, twins per script (families whose letters in that script differ less than one font's own re-renders), which the page folds into one row. Bound to the exact encoder and preparation hashes.
- `catalogs/`: one file for each of the other catalogs, names, links and vectors, no fonts, built by `scripts/catalog-files.mjs` and `scripts/demo-catalog-build.mjs`; `popular.json` holds the families of all of them that are in wide use, the classics and what designers show now, `index.json` names the files. Only sources `bench/foundries.json` lets ship are written here; the rest stay in `.data/catalogs/withheld/`.

Adding fonts requires references only; changing the encoder requires regenerating every catalog. The commands are in [development.md](../../development.md) and at the end of bench/style.md.

The PyTorch checkpoint `best.pt` is not committed (the repository holds scripts and JSON only); training writes it locally.
