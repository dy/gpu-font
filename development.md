# Development

## Before a pull request

- `npm test`: the JavaScript suite (also run by CI on every push) and the Python suite.
- `npm run stamp` after changing a page, stylesheet, module or the version, so the pages pin the new content and link the new release.
- `node checks/catalog-demo.mjs` with `npm run demo` running, after changing the page or the matcher: the browser suite.
- A model or catalog change goes through `node checks/encoder.mjs` and `npm run demo:build`, which rebind `site.json`; the figures in README and bench come from those files, never by hand.
- Benchmarks are frozen: a change to a pinned preparation file needs the byte-for-byte check and a `repins` entry (bench/style.md); `node scripts/python.mjs -m train.style_bench repin --name bench --reason "…"` (and `--name catalog`) does both, keeping the move only when every stored render prepares to the same pixels.

## Run the demo

The page runs straight from the repository, as [GitHub Pages](https://dy.github.io/gpu-font/) serves it: no build and no font files. It reads the model and catalogs from `models/encoder/`, the other catalogs' match previews from `previews/` (DaFont's from DaFont's site), and loads every font from Google Fonts.

```sh
npm run demo          # http://localhost:4179
node scripts/og.mjs   # og.png, the link preview, captured from the running page
node scripts/python.mjs scripts/previews.py   # previews/, a 64-pixel picture of each shipped face, after demo:build
```

`npm run demo:build` refreshes `site.json` (catalog list, checksums, byte sizes, measured figures) after the model or a catalog changes. The page keeps the model and each catalog in Cache Storage under those checksums, so a browser downloads again only the files whose checksum changed. WebGPU needs localhost or HTTPS.

`npm run stamp` pins each page's stylesheets and modules to their content hashes (`?v=` and an import map). GitHub Pages lets browsers cache every file for ten minutes on its own, so without it a page can run another deploy's script. Run it after changing any page, stylesheet or module; `tests/stamp.test.mjs` fails until you do.

The repository holds scripts and JSON, plus `og.png`, the link preview. Fonts, other images and PyTorch checkpoints stay in the ignored `.data/` and `*.pt` files; training and evaluation rebuild them ([corpus](bench/corpus.md), [style references](bench/style.md#reproduce), [sample fonts](bench/hundred.md)). Tested with Node 25.9.0 and Python 3.14.6:

```sh
npm ci
npx playwright install chromium
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

To use another Python, set `GPU_FONT_PYTHON=/absolute/path/to/python`.

On the page:

- Drag the crop to move it, its edges or corners to resize. Arrow keys move it, Shift + arrows resize, Home selects the whole image.
- The pencil and eraser edit any source. ⌘Z or Ctrl+Z undoes a stroke.
- Type in a match's preview to compare your own text.
- Under Model, the resolution menu (100% to 10%) shows how smaller text matches.
- Download JSON exports the exact model input, embedding and ranking.

## Modules

`createMatcher` (`src/match.mjs`) is the package entry. The steps are separate modules if you need them: `prepareLine` (`src/line.mjs`) cuts the crop into up to three 128×48 windows, `src/network.mjs` and `src/network-gpu.mjs` run the network, and `src/catalog.mjs` ranks and folds. `src/references.mjs` and `src/font-file.mjs` build My fonts catalogs on the Catalogs page.

`createReader` (`src/reader.mjs`) runs the line reader on the strip `prepareLine`'s `line` sampler gives, and `rerank` (`src/sametext.mjs`) sets the shortlist in a text through `drawLine` (`src/references.mjs`), on the page with the fonts installed on the visitor's machine too (`installed.mjs`); the reader is trained by `train/read.py` on the style stream's views ([bench/reader.md](bench/reader.md)) and exported to `models/reader/reader.json`, which `scripts/demo-catalog-build.mjs` records in `site.json` when present.

A crop reaches the frozen preparation by its readings (`src/clean.mjs`): what lies round the surface its text stands on painted out (`src/surface.mjs`), each of its lines as it stands, cleaned as well unless already two-tone, and turned level as well when steep; the page, `createMatcher` and every photo read (`scripts/photos.mjs`) read a crop the same way and keep each family's best reading. The preparation modules themselves, `src/input.mjs`, `src/prepare.mjs` and `src/line.mjs`, are the bytes the encoder records; `tests/match.test.mjs` fails when one changes, and a change means a new model. Candidate cleaners are measured with `--clean <name>` on any read (`scripts/clean-candidates.mjs`).

## Catalogs

A catalog is a JSON file of reference vectors, bound to the exact model that made them. Retraining the model means reindexing every catalog, and publishing a new minor version: users pin `^0.x`, so their own catalogs keep loading until they upgrade. Share links (`?style=`) carry the model's first 8 hex digits and stop showing matches under a new model.

- **Google Fonts**: every family except color, emoji and letterless ones, from Chromium renders of each face, at the revision `bench/corpus.json` pins. A family Google published since is a `google-fonts` row of `bench/open-releases.json`, indexed as below and joined to the catalog. Families Google has delisted stay, marked: `node scripts/python.mjs scripts/google_listing.py check` asks Google what it lists and serves (two minutes, `bench/google-listing.json`), and `… label models/encoder/google-fonts.json` marks the catalog; faces Google no longer serves get a stored picture.
- **Other free sources** (Fontsource, Fontshare, Uncut, Velvetyne and more; each under its own licence): `node scripts/catalog-files.mjs` indexes the font files pinned in `bench/open-fonts.json`, in Chromium, with the same builder My fonts uses. A variable file is indexed as its named instances, static files `node scripts/python.mjs scripts/instances.py` writes to `.data/fonts-open/instances/` with the manifest `instances.json` (run it first, after the inventory changes); the previews draw the same files. To add a new release without rebuilding the rest: add its row to `bench/open-releases.json`, pin it with `scripts/open_releases.py`, then `scripts/open_fonts.py --add "Name,Name"`, `scripts/instances.py`, `node scripts/catalog-files.mjs --add <source>`, `npm run demo:build` and `scripts/previews.py --new`. A new font needs no training. Only names, links and vectors are committed; the fonts stay in `.data/`.
- **Foundries' own specimens**: `node scripts/specimens.mjs <ids>` reads the typeface pages of a foundry whose terms say nothing against it and whose entry in `bench/foundries.json` carries `decision.ship`; it refuses any other. A page's own words are set again in that page, in its own web fonts, at 96 px in black on white, and photographed, one face at a time; a foundry that shows pictures gives its pictures. No font file is kept. Then `scripts.preview_catalog .data/previews/specimens/<id> --output .data/catalogs/specimens/<id>`, `node scripts/foundries.mjs`, `npm run demo:build` and `scripts/previews.py --new`. None of these pictures trains the model. A foundry's page is described in one line of `SITES`: its typeface pages, and where the page calls a font by a code, `font`, the name to read it as.
- **macOS's typefaces**: on a Mac, `node scripts/python.mjs scripts/system_fonts.py` gathers what the system installs (Helvetica, Times, Futura, San Francisco) into `.data/manual/macos.zip`, which the inventory indexes as source `apple-system`. The catalog ships names, links and vectors.
- **One typeface, one family**: `npm run demo:build` joins the families a source splits by weight, optical size or format (Gilroy-Bold, DM Sans 24pt, Acumin Variable), every face kept with its id (`gathered`, `scripts/catalog-sources.mjs`).
- **Use**: `node scripts/popularity.mjs` counts how often each family is drawn on the development websites and named in the development forum threads, writes `bench/popularity.json` and puts a `level` on every shipped face; the ranking adds it where a crop leaves doubt (`src/catalog.mjs`). The classics of `bench/classics.json`, a list by hand, and the typefaces `scripts/watch.mjs` saw get level 2 at least, which puts them in Popular. Run it after a catalog gains a family, and again once `npm run demo:build` has shipped it, since only a shipped family is counted; the build refuses levels that disagree.
- **Learned rows**: `node scripts/embeddings.mjs screens retina forum specimens`, then `node scripts/learned.mjs`, add to each font the centres of its pictures on the development websites, in the development forum threads and in Wikipedia's articles on typefaces, and make the `in-use` catalog of the fonts no other catalog holds, each met in two places or shown by one article. Nothing is trained, so new captures reach the catalogs in minutes. Font files that name a font by a code are read through `bench/drawn-names.json`.
- **Website pictures**: `node scripts/web_screens.mjs` collects them at one pixel to the point, with `--scale 2` as a Retina screen shows them (`.data/screens-2x`). `node scripts/python.mjs -m scripts.web_seen .data/screens` (or `.data/screens-2x`; macOS Vision, a Mac) then looks at each, and one that does not show its line, a menu or a notice being in the way, is left out of every read, of the learned rows and of training.
- **Popular**, what the page opens with, is Google Fonts and `models/encoder/catalogs/popular.json`, which `npm run demo:build` cuts from the other catalogs: every family of level 2 and up.
- **What is new**: `node scripts/watch.mjs` reads the feeds where foundries announce fonts and designers show them, and lists the names no catalog holds: what to add next.
- Sources without verified permission ship only by a decision recorded in `bench/foundries.json` (DaFont, Adobe Fonts, which has since said by email it has no issues with the approach, and Pangram Pangram, which gave its permission to train on its library); MyFonts stays local. WhatFontIs, whose terms say nothing on collection, ships from its own renders (`.data/previews/whatfontis-archives`). `catalogs.html` shows each source's terms.

A new shipped catalog also needs its entry in `catalogs` (`src/match.mjs`) and its id in `src/match.d.ts`; the tests fail until both list it.

## Data

Everything collected lives under `.data/` and is used for training, for a read, or for a catalog; a set collected for a read not yet written is listed as such. `bench/foundries.json` records each source's terms.

| Set | Where | Used for |
|---|---|---|
| Google Fonts, 2,004 families | `.data/fonts`, `bench/corpus.json` | training; the catalog benchmark; the Google Fonts catalog |
| Open font files, 8,740 families from GitHub, Debian, Font Library, Pangram Pangram and 30 more sources, hand-downloaded ones in `.data/manual` | `.data/fonts-open`, `bench/open-fonts.json`, `bench/open-releases.json` | training (nine families in ten); the held-out read (`train.style_open`, one in ten); the file-built catalogs |
| Adobe Fonts and DaFont captures, foundries' own specimens, the pilot sets | `.data/previews` | the capture-built catalogs (`scripts.preview_catalog`); MyFonts stays local, its terms a ban; of these only DaFont's train |
| WhatFontIs-Bench photographs | `.data/whatfontis` | development part: training views and checkpoint selection; final part: the photo read (`scripts/whatfontis.mjs`) |
| Photographs of fonts in no catalog | `.data/style/photos-absent.*` | rejection calibration at export |
| DaFont faces known by pictures alone: its own preview lines beside the forum requests they answered, 9,405 faces | `.data/style/pictures.*` (`train.style_pictures`) | classes and training views of a run with `--answers`, by the maintainer's decision; 2,782 more requests, searched among 20,000 previews, select its checkpoints |
| Lines of digits and of punctuation in the validation families | `.data/style/marks.*` (`train.style_marks`) | the cross-letter read: a face's style in glyphs that are not letters (`train.style cross_read`) |
| DaFont forum requests, the finder set, the photo controls | `.data/dafont`, `.data/finders`, `.data/photo-controls` | reads (`scripts/dafont.mjs`, `scripts/finders.mjs`, `scripts/photo-controls.mjs`) |
| DaFont forum threads: every identification request the forum settled, with the asker's picture, its text lines boxed by macOS Vision | `.data/forum/dafont` (`scripts/dafont_forum.py`, `scripts/forum_boxes.py`) | threads split by hash: nine in ten pack as training views (`train.style_forum`), one in ten is the forum read (`scripts/forum.mjs`); the posters' pictures, never shipped |
| Web screenshots: lines from the top sites' homepages, labelled by the font Chromium drew | `.data/screens`, at Retina's two pixels to the point `.data/screens-2x` (`scripts/web_screens.mjs`), those that show their line (`scripts/web_seen.py`) | sites split by hash: nine in ten pack as training views (`train.style_screens`), one in ten, less those leading to a host a development site also led to, is the read (`scripts/screens.mjs`, `scripts/popular.mjs`); other people's designs, never shipped; their fonts' use and their crops' centres are (`scripts/popularity.mjs`, `scripts/learned.mjs`) |
| Every real crop with a known font, read once by the shipped encoder | `.data/reads/<encoder>` (`scripts/embeddings.mjs`) | a ranking measured in minutes without the browser (`scripts/ranked.mjs`, for `popular.mjs`, `whatfontis.mjs` and `forum.mjs`, the last two with 300 pictures read in the browser as well to check it), and the learned rows (`scripts/learned.mjs`) |
| The pictures of Wikipedia's articles on typefaces, 428 articles | `.data/photos/wikipedia` (`scripts/wikipedia_specimens.py`) | learned rows of the classics; never shipped, never training the model |
| The pictures of Fonts In Use's feed, 38 uses of 100 typefaces | `.data/photos/uses` (`scripts/watch.mjs`, `scripts/uses.py`) | the read of posters, covers and sites named by people (`scripts/uses.mjs`) |
| Surface textures, 383 CC0 diffuse maps from Poly Haven, none the benchmark used | `.data/textures` (`scripts/textures.mjs`) | photographed training views (`train.style_data.surface`) |
| Twins across every catalog, per default face and script, from the teacher | `.data/style/twins.json` (`train.style twins`, also written by the catalog export) | the file-built catalogs' faces (`scripts/catalog-files.mjs`), and twin credit in every read (`scripts/photos.mjs`) |
| Wikimedia Commons photographs filed by typeface | `.data/photos/commons` (`scripts/commons_typefaces.py`, `scripts/text_boxes.py`) | the Commons read (`scripts/commons.mjs`) |
| Type specimen books from archive.org | `.data/specimens` (`scripts/specimen_books.py`) | collected for a historical print read; captions still to be parsed into labels |
| Wikidata typefaces, Fonts In Use ids, popularity | `.data/canon` (`scripts/canon.mjs`) | `bench/canon.json`, the typefaces worth collecting |

## Test

```sh
npm test
npm run test:demo     # with the demo running; needs a Chromium with WebGPU
```

## Publish

The npm package holds the entry, the modules it imports, its types, the model, the line reader and the shipped catalogs; `tests/package.test.mjs` checks the tarball against the imports. `npm publish` runs `node --test` first.

```sh
npm pack --dry-run    # list what ships
npm publish
```

## More

- [bench/style.md](bench/style.md): the current encoder, its benchmark and results.
- [bench/photos.md](bench/photos.md): photos, real forum requests and the shared font-finder set.
- [todo.md](todo.md): what's next. [research.md](research.md): background.
- Earlier experiments, not shipped: [ten fonts](bench/ten.md), [a hundred fonts](bench/hundred.md), [weight and italic](bench/faces.md), [deskew](bench/preparation.md), [retrieval pilot](bench/report.md).
