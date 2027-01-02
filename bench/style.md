# Style encoder

The requirements: the original font in the top five from 5–10 characters; any catalog JSON works with the same encoder; uppercase matches lowercase, one script matches another where the font has both, hand drawings find style matches; matches carry their weight and style. The shared encoder before this work ranked the Roboto demo sample 29th, with Grandstander and Azeret Mono in its top five, Roboto's 937th and 770th nearest designs by their letters.

## Ground truth for style

`train/style_teacher.py` renders the same glyphs in every face and compares them glyph by glyph: 62 Latin letters and digits, 64 Cyrillic, 48 Greek, 200 common Hanzi, and the most widely covered characters of 18 more scripts with at least ten families. Each script scales by a reference glyph (Latin `H`, Cyrillic `Н`, Hanzi `国`) and shares a baseline, so proportions stay; the distance is the mean normalized squared difference of lightly blurred glyphs both faces contain. Faces are every static file and each hundred along variable weight axes: 8,132 faces of 2,004 families.

Renderer noise sets the resolution. Re-rendering one face with a third-pixel shift and its hinting removed moves it by a median 0.0088 (95th percentile 0.0148, 300 faces). Faces closer than the median are **twins**, pairwise and never chained: 483 of 1,973 Latin-capable families have one. Lora and Parastoo are 0.0012 apart; Roboto, Vazirmatn and Heebo 0.0035. Weights 100 apart in one file differ by a median 0.0157, so this resolution cannot separate adjacent weights; weight is scored with a ±100 tolerance.

Since the student's release the teacher takes every collected font file as well as Google's: `train/style_fonts.py` lists Google's families from bench/corpus.json and the open ones from bench/open-fonts.json with their letters, an open face names its store so the renderers find its file, and open faces come after Google's in faces.json so every stored benchmark index keeps its face. An open family's role is a fixed rule, not a drawn split: one in ten by the hash of its id is `held-out` (`open_role`; a variable twin's id, `-variable` or `-vf`, hashes as its family's, so one design never splits), a role no training run names, so a model trained on the rest still has an open read (`train.style_open plan --held-out`), whatever is collected later. Open families have no Google taxonomy, and the category and tag losses already skip a family without labels. They brought 26 scripts the Google set lacked (48 in all), so a warm start carries a checkpoint's script and tag rows over by label and lets new labels start fresh (`adapt_heads`).

The distance recovers near-duplicates and derivatives exactly. Beyond the nearest twenty designs it stops tracking perceived style (Bodoni Moda ranks 171st for Playfair Display), so broad style classes come from Google's own taxonomy: METADATA categories and the weighted `tags/all/families.csv` classes at the pinned commit.

## Training views

`train/style_data.py` generates every view from a face, a script and a seed; nothing is stored and the text never repeats. Strings of 1–24 characters use each face's common characters (frequency-weighted Latin, 3,000 common Hanzi, 2,000 Hangul syllables, the face's own letters for rare scripts) in lower, upper, title and mixed case, sizes 14–72 px, occasional letter-spacing, and screenshot damage: dark mode, low contrast, rotation, rescaling, blur, JPEG, noise and clipped edges. Pixels pass through the browser's own `prepareLine` in a persistent Node child (`scripts/style-prepare.mjs`), byte-identical to the batch preparation. Twelve workers produce about 1,400 views per second. Stored Chromium renders of the training families (116,608) add the browser rasterizer to every batch.

Since the student's release, one flat render in seven wears a display effect (outline, drop shadow, extrusion), the forum pictures' failure mode, and the 2,980 WhatFontIs development photographs of Google families join the stored Chromium views as training views, each in the face of its photographed weight and holding a fixed eighth of each step's 32 stored views (pooled with 210,000 renders they would be seen four times in a run); the 3,795 final photographs stay the held-out read.

The tenth step's two view changes are options since, off unless asked: `--clean` is the share of views read through the page's cleaner (`page_clean`, pixel for pixel src/clean.mjs), `--arc` the share of damaged views set along a circle.

Sketch views (the fine-tune) thin each rendering to one-pixel centre lines (Zhang–Suen, every stroke kept), redraw them with a round pen proportional to the text size, then add a smooth wobble and a slight tilt.

## Objective

Each batch holds 32 faces and, for each, one of its sixteen nearest designs, two views apiece. The loss has three parts over proxies for every training face:

- **identity**: margin softmax (scale 30, margin 0.15); a face's twins share its target;
- **geometry**: each view's similarity profile over all faces (temperature 0.05) matches the letter-by-letter profile of its face (temperature 0.02), within the script the distance covers;
- **heads**: weight, italic, script, Google category and fine class, read linearly from the normalized embedding and shipped with it.

## Frozen benchmark

`train/style_bench.py` froze the evaluation before any style result: 9,409 Chromium canvas renders of static instances (so optical sizing cannot change a face), each random 5–10 characters: 300 families seen in training, the 301 development families that select checkpoints, and the 300 final families held out as a swapped catalog. Default, bold and italic faces; lower, upper, title and mixed case; one other-script query per face where the family has one; 1,426 degraded (75% size, JPEG 70) and 1,405 dark-mode copies; and a Hanzi slice of 406 queries. A separate synthetic slice of 2,214 sketches applies the training sketch transform, with fixed seeds, to clean Latin development and test renders at 32 px and above: it bounds real drawings from above.

Its dependency pins have moved only when preparation output was verified identical on every stored render: once for `scripts/corpus-prepare.mjs` (input validation), then for `src/prepare.mjs`, `src/input.mjs` and `src/line.mjs` (crop edges, below), and once more for `src/line.mjs` and `src/input.mjs` when the line reader's `line` sampler was added beside `windows` ([reader.md](reader.md)): the catalog benchmark's 27,703 renders prepared again to the same pixels (`train.style_bench repin`), and the frozen benchmark, whose own render manifest was found overwritten by the catalog's, moved on that proof. Each move is a `repins` entry in the manifest, with its evidence.

A model trained on every family cannot be read on held-out families, so the same planner builds a catalog benchmark (`--name catalog`, its own text seed) over all 2,004 families: a validation role of 6,852 queries (default face, Latin lower and title, a degraded copy, one native line) that selects checkpoints of whole-catalog runs, and a test role of 20,851 queries in the frozen recipe, read once per released model. `train.style final`, `breakdown` and `deploy` measure a run on the benchmark its training roles allow.

Every query searches per-face references of all families: lowercase and uppercase Latin lines, plus two lines per other script, averaged per face. A result counts when the true family, or a twin of it, is in the top five.

## Results

`train/style.py` warm-starts from earlier checkpoints and trains 1,403 families (5,827 faces). The development families select checkpoints and the 300 test families never enter training or selection. The first style model was the 1.36M-parameter encoder after 30,000 steps, 2.5 hours on an M4 Max. The same objective on the 350K-parameter encoder reached 62.8% development top-five after 10,000 steps, where the large one had 67.8%: with unlimited text, capacity pays, unlike the earlier capacity probe on 32 fixed strings per alphabet. The deployed model takes that further: 10,000 more steps, then a 1.5× wider encoder of 3.04M parameters for 20,000 ([second step](#second-step-longer-then-wider)).

Catalog references rendered by Chromium match browser crops far better than FreeType renders of the same lines. Chosen on development families only ([comparison](style-references.json)):

| Development families | FreeType references | Chromium references | Both averaged |
|---|---:|---:|---:|
| Top-5 (twins count) | 75.0% | **83.5%** | 82.5% |
| Top-1 | 49.5% | **62.1%** | 60.9% |
| Weight error of the matched face | 21 | **9** | 12 |
| Signed weight bias | +16 | **−2** | +5 |

Final report on the frozen benchmark, every model against the same Chromium per-face references of all 2,004 families ([report](style-quality.json)):

| | Previous encoder | Interim (case-diverse) | Style, 350K | Style, 1.36M | **Style, 3.04M (wider-20k)** |
|---|---:|---:|---:|---:|---:|
| Held-out families, top-5 | 60.4% | 65.7% | 72.0% | 84.3% | **87.3%** |
| Held-out families, top-1 | 37.3% | 42.3% | 49.5% | 62.5% | **68.6%** |
| Held-out, 8–10 characters, top-5 | | | | 87.7% | **89.4%** |
| Held-out, 5–7 characters, top-5 | | | | 81.2% | **85.3%** |
| Held-out, clean Latin, top-5 | 64.8% | 71.3% | 75.2% | 87.9% | **90.5%** |
| All roles, uppercase / lowercase, top-5 | 60.7% / 54.2% | 65.6% / 63.0% | 73.5% / 70.7% | 85.6% / 83.8% | **89.1% / 87.7%** |
| All roles, degraded, top-5 | 41.5% | 49.1% | 59.1% | 75.0% | **80.0%** |
| All roles, Hanzi, top-5 | 9.3% | 8.5% | 34.3% | 49.2% | **55.7%** |
| All roles, other scripts, top-5 | 34.6% | 35.2% | 51.8% | 64.0% | **70.4%** |
| Top-5 answers in the true Google category | 72.5% | 73.8% | 75.6% | 78.3% | **79.3%** |
| Top-5 answers that can draw the query's script | 94.2% | 94.1% | 97.5% | 98.6% | **99.1%** |
| Weight error of the matched face, held-out | 8 | 9 | 10 | 8 | **5** |

Strict top-five (twins not credited) is 86.9% on held-out families, top-one 66.5%; seen families contain more near-duplicates (strict 72.9%, twins counted 87.1%). Dark-mode copies score exactly as their light originals: the preparation inverts polarity to identical pixels. The eight reported demo samples all rank first.

Typed verdicts, from the heads: italic 97.6%, script 97.2%. The weight head is weak (82 on the 100–900 scale), so weight comes from the matched face instead (5).

The shipped model trains on every family (`catalog-30k`: 10,000 more steps of the wider encoder, then 30,000 on all 2,004 families with checkpoints selected on catalog validation), so it is read on the catalog test instead: 20,851 crops in the frozen recipe, on text never used in training or selection, against references at three sizes. The same test for the two earlier encoders, and the frozen benchmark's held-out figure of the model before it, for scale:

| Twins counted | Previous encoder, catalog test | Interim, catalog test | wider-20k, frozen held-out | **catalog-30k, catalog test (shipped, 6-bit)** |
|---|---:|---:|---:|---:|
| Top-5 | 61.1% | 67.2% | 87.3% | **92.8%** |
| Top-1 | 36.3% | 41.4% | 68.6% | **73.5%** |
| 8–10 characters, top-5 | | | 89.4% | **95.1%** |
| 5–7 characters, top-5 | | | 85.3% | **90.8%** |
| Clean / degraded / dark, top-5 | | | | **93.5% / 88.0% / 94.7%** |
| Title / capitals / lowercase, top-5 | | | | **95.5% / 94.7% / 92.8%** |
| Latin / other scripts / Hanzi, top-5 | | | 88.4% / 75.1% / 57.7% | **94.1% / 80.6% / 65.0%** |
| Weight error of the matched face | | | 5 | **6** |

Strict top-five is 84.1%, top-one 63.5%. The test was read twice for this model: once with 48 px references (91.7% / 71.4%, the size table in the third step) before the reference sizes were chosen on validation, then as shipped.

## Second step: longer, then wider

The first model's errors were not near-duplicates. On development families only 5.8% of wrong first answers sit within 0.03 of the truth by letter distance (three times the renderer noise); the median wrong answer is 0.082 away. The model underfit: 41% of training views were right, families it trained on scored no better than unseen ones, and development accuracy was still rising when the schedule ended. Retrieval was already right: keeping reference lines apart, or scoring windows apart, gained nothing over averaging them.

Two continuations of 10,000 steps from that model, same learning rate, compared on development families (top-5, and top-1 for all queries):

| | All | Capitals among lowercase references | Other scripts among Latin references | Degraded | 5–7 characters |
|---|---:|---:|---:|---:|---:|
| Start | 83.5% / 62.1% | 45.4% | 40.9% | 74.4% | 79.5% |
| View-to-view loss, each face's two views in opposite cases | 84.0% / 62.2% | **53.2%** | 40.9% | 75.2% | 80.4% |
| Plain continuation | **84.5% / 63.3%** | 46.2% | **44.2%** | **76.2%** | **81.9%** |

The view loss taught case but cost everything else, so it stays off (`--pairs`). `widen` then duplicates each channel and divides its outgoing weights, so the 3.04M-parameter encoder starts with the exact function of the plain continuation (outputs within 3.8e-6), and trains 20,000 steps on a fresh data seed (4.5 hours on a busy M4 Max). Development top-five rose from 84.5% to 88.0% and top-one from 63.3% to 68.5%, still climbing at the end; training views went from 41% to 45% right. The held-out test, run once, is in the table above.

## Third step: references at three sizes

The whole-catalog model on the catalog test with 48 px references, 20,851 crops, 91.7% top-five (twins counted), splits by text size:

| Size | 16 px | 20 px | 24 px | 32 px | 40 px | 48 px | 64 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-5 | 82.3% | 89.8% | 91.9% | 94.6% | 94.2% | 95.0% | 94.2% |

From 32 px up the model is at 95%; the gap is small text, and a wider encoder sees the same eight-pixel x-height. The other side of the match is the reference: every catalog vector came from lines drawn at 48 px, and a 16 px crop upscaled to the model's window looks unlike a 48 px line shrunk to it. The same lines drawn at 24 and 16 px too, all averaged into the face's vector (`src/references.mjs` SIZES, shared by the page's My fonts and the repository's renderer), on catalog validation with the exported model:

| References | All | First | 16 px | 20 px | 24 px | 32 px | 64 px | Degraded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 px | 90.4% | 72.0% | 77.4% | 87.9% | 90.8% | 95.4% | 93.3% | 85.8% |
| 48 + 24 | 91.4% | 74.8% | 79.0% | 90.1% | 92.3% | 95.8% | 93.3% | 86.6% |
| **48 + 24 + 16** | **92.5%** | 74.3% | **83.7%** | 91.8% | 93.6% | 95.1% | 93.2% | 88.5% |
| 24 + 16 | 91.6% | 72.8% | 83.7% | 91.2% | 92.2% | 94.4% | 91.6% | 88.0% |

Two points of top-five with no training and no download cost: the catalog still holds one vector per face and case. On the catalog test the shipped model went from 91.7% to 92.8% top-five and 71.4% to 73.5% first, 16 px crops from 82.3% to 87.7%. Large sizes need the 48 px lines and small ones the 16 px lines; 32 px added (92.4%) or 32 and 20 px added (92.4%, first 75.3%) gain nothing more for a proportionally slower build. Building a catalog draws three times as many lines, in the page as in the repository.

## Fourth step: 64 numbers

The catalog's vectors are 3.3 MB of its 3.5 MB gzipped download, so halving the embedding halves the download. Font styles are not clusters: 95% of the reference variance lies in 39 of the 128 numbers, and the leading 64 principal directions of the unit reference-line embeddings (every face, case, script and size) carry 99.1% of it. `train.style project` folds those directions into the head, so the encoder puts out 64 numbers whose unit vector is the projected direction of the old embedding, and refits the typed heads on the projected lines (`--dimensions 64`; the page, the catalogs, the style links and the readers take the width from the model since). The fold alone costs a point, since the basis is fit on lines that are mostly Latin and the network never trained for 64 outputs; 5,000 steps of the usual training from the folded model (`catalog-30k-64r`, learning rate 5e-5, selected on catalog validation) give it back with interest. Catalog validation, exported models, references at three sizes:

| Exported model | Numbers | Top-5 | First | 16 px | Degraded | Other scripts | Photos, top-5 / first |
|---|---:|---:|---:|---:|---:|---:|---:|
| catalog-30k (shipped) | 128 | 92.47% | 74.31% | 83.5% | 88.4% | 83.7% | 54.9% / 32.5% |
| folded | 64 | 91.42% | 73.29% | 82.0% | 87.7% | 80.6% | 54.4% / 31.8% |
| **folded, then 5,000 steps** | **64** | **92.62%** | **75.06%** | 83.9% | 89.1% | 83.1% | 54.9% / 32.1% |

The 64-number model is the teacher of the separable student below and the fallback release if the student misses its gate.

## Fifth step: a separable student

The last two blocks hold 77% of the encoder's weights and see a 6×16 grid. Rebuilt with depthwise-separable convolutions past the first block (`font-sep96-192-288-384-384-v7`: a 3×3 filter per channel, then a 1×1 mix), the same widths hold 373k weights instead of 3.04M. Nothing of the dense model transfers into that shape (`widen` refuses it), so the student learns the 64-number teacher's embedding: at each step the teacher reads the clean render of a view and the student, reading the damaged or photographed one (40% photographs), follows that direction (cosine distance, weight 10) on top of the usual identity, geometry and head losses, from the teacher's heads and proxies. The control is the same run without the teacher: same architecture, 10,000 steps, seed and views. Catalog validation and the development photographs, twins counted:

| 10,000 steps from scratch | Top-5 | First | Photos, top-5 / first |
|---|---:|---:|---:|
| Direct, no teacher | 75.6% | 50.5% | 37.0% / 16.9% |
| **Distilled from catalog-30k-64r** | **86.8%** | **64.7%** | **56.7% / 31.5%** |
| The teacher | 92.6% | 75.1% | 54.9% / 32.1% |

The teacher is worth 11 points on validation and 20 on photographs at equal steps, and the student already passes its teacher on photographed text. It trailed the teacher by 5.8 points on validation after 10,000 steps against the teacher's 105,000, so it continued for 20,000 more from its best checkpoint at half the learning rate (`student-30k`), rising to 90.4% by step 17,500 and flat after. Then its weights were clustered to 4 bits: each layer's values, scaled per output row, k-means'd into 16 shared values (Deep Compression), the indices fixed and the codebooks, scales, biases and heads retrained for 3,000 steps with the teacher (`--cluster 4`); the file then holds each layer's codebook and every weight's index. Exported models, validation and development photographs:

| Exported model | Weights | Top-5 | First | 16 px | Degraded | Other scripts | Photos, top-5 / first | Encoder, gzipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher, 6-bit (catalog-30k-64r) | 3.04M | 92.6% | 75.1% | 83.9% | 89.1% | 83.1% | 54.9% / 32.2% | 2.15 MB |
| Student, 6-bit (student-30k) | 373k | 90.3% | 70.1% | 80.1% | 85.9% | 81.1% | 64.7% / 38.7% | 0.35 MB |
| Student, 4-bit clustered (student-30k-q4) | 373k | 89.2% | 68.0% | 78.6% | 84.6% | 79.5% | 63.0% / 37.2% | 0.27 MB |

The student misses the one-point gate on rendered text by 2.3 points and beats the teacher by ten on photographs, at a sixth of the download; clustering to 4 bits saves 80 KB more for 1.1 points, which is not worth it at this size, since the file is mostly the heads, scales and biases by then. The 6-bit student is the shipped model; its release read is under [By requirement](#by-requirement) and [Catalog](#catalog). A wider student (128 to 512 channels, about 0.7M weights) is the next single change for the render gap.


## Sixth step: every collected font, effects and photographs

`open-30k` continues the shipped student (its weights, proxies re-imprinted, the script head widened by label for the scripts the open files brought) on the enlarged data: Google's 8,132 faces and 8,623 faces of 4,112 open families (Debian, Font Library, Fontshare, Uncut, Velvetyne, Use & Modify and the smaller sources, one family in ten held out), the teacher rebuilt over all 16,755 faces, one flat render in seven wearing a display effect, and the 2,980 WhatFontIs development photographs as an eighth of each step's stored views. Same teacher (`catalog-30k-64r`), learning rate 5e-4, 30,000 steps, `--photo 0.4`, checkpoint selection on catalog validation as before:

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 | 90.4% | 70.3% | 65.5% | 39.9% |
| 2,500 | 88.9% | 67.9% | 67.8% | 42.7% |
| 5,000 | 89.5% | 68.8% | 67.3% | 40.6% |
| 10,000 | 90.3% | 70.6% | 70.1% | 44.8% |
| 15,000 | 90.5% | 71.4% | 70.4% | 44.8% |
| 20,000 | 91.3% | 71.8% | 73.5% | 49.5% |
| 25,000 | 91.5% | 72.3% | 74.4% | 50.8% |
| 30,000 | 91.7% | 72.5% | 75.0% | 50.6% |

The warm start dips at 2,500 while the new faces take their proxies, is back by 10,000, and then climbs past the student on both counts; photographs gain 9.5 points on top five and 10.7 on first place, renders 1.3 and 2.2. Its release read is under [By requirement](#by-requirement) and [Catalog](#catalog).

## Seventh step: GitHub's long tail

`open2-30k` continues `open-30k` on everything collected since: 7,902 open families (GitHub's long tail and Luuse after Debian, Font Library and the foundries), the teacher rebuilt over 26,974 faces of 9,906 families, 24,938 of them training (11,981 with a twin, one open family in ten held out), 217,664 stored Chromium views and the 2,980 development photographs. The open files draw 158 scripts, so the script head grows from 48 rows to 158, carried by label. Same teacher, learning rate 5e-4, 30,000 steps, `--photo 0.4`, selection on catalog validation. The run fits 32 GB: the teacher's distances are taken in blocks from a memory-mapped glyph file (peak 8 GB where the whole matrix needed 32), each step is two half-batches with the gradients summed, and the process tree peaked at 21 GB with 4.6 GB on the device.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 | 91.7% | 72.5% | 74.9% | 50.7% |
| 2,500 | 90.5% | 70.2% | 72.0% | 47.3% |
| 5,000 | 90.7% | 71.2% | 72.9% | 48.7% |
| 10,000 | 91.4% | 72.9% | 71.4% | 45.0% |
| 15,000 | 92.0% | 73.5% | 72.6% | 47.4% |
| 20,000 | 92.0% | 73.9% | 75.3% | 51.3% |
| 25,000 | 92.6% | 74.4% | 75.7% | 52.1% |
| 30,000 | 92.8% | 74.3% | 75.9% | 51.9% |

The same dip and recovery as the sixth step, a point higher throughout. Its release read, the exported model on the catalog test: 92.12% top five and 73.14% first against 91.92% and 72.09% for `open-30k`, read again under the rebuilt teacher (91.92% and 72.08% in its own report: the rebuilt teacher moved nothing). The gain is where the new material is: other scripts 84.4% top five from 81.7%, Cyrillic 90.1% from 88.8%, Hanzi 65.1% from 63.9%, Latin level at 92.9%; the photographs the model trains on gain a point. Twins are read pairwise from the teacher's matrix at each step now, so the setup holds no list of them.

The model file is smaller with three times the scripts: 335 KB gzipped against 369 KB. The heads' numbers, meant at six decimals, were written at seventeen, the digits of a float32 read as a double, and so were every layer's scales and biases; the exporter now writes head weights at four decimals (a logit moves under 0.0004 on a unit embedding, a predicted weight under 0.12 units; on a million random embeddings the script choice changes three times) and scales and biases as the shortest text that reads back to the same float32, which loses nothing. The capture compiler writes each row's scale at six digits as the Google catalog does: 1.8 MB of text out of DaFont's file.

## Eighth step: photographed surfaces and web screens

`photo-30k` continues `open2-30k` for photographs. Half the streamed views are rendered as WhatFontIs-Bench composites its pictures, with the ranges its development labels give: ink on a crop of one of 383 CC0 Poly Haven textures (`scripts/textures.mjs`, none of the 43 the benchmark used) that shades the letters too, contrast from a quarter up, light letters on dark now and then, a cast shadow or glare, worn print or a display effect, uneven light, mild blur and sensor noise, and a camera a little off the normal, at times well off it (`train.style_data.surface`). Beside the renders, the captures of the web: 18,506 lines cut from the homepages of the development sites, nine sites in ten by the hash of their origin, each labelled by the font Chromium drew it with (`train.style_screens`), and the 2,980 development photographs, a quarter of each step's stored views. Same teacher, learning rate 5e-4, 30,000 steps, `--photo 0.5`, selection on catalog validation; the process tree peaked at 20 GB.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 | 92.8% | 74.3% | 75.9% | 51.9% |
| 2,500 | 91.6% | 72.0% | 73.0% | 49.1% |
| 5,000 | 91.6% | 73.1% | 73.3% | 48.2% |
| 10,000 | 91.9% | 73.1% | 72.4% | 47.1% |
| 15,000 | 92.4% | 73.8% | 73.7% | 50.3% |
| 20,000 | 92.5% | 74.4% | 75.2% | 51.8% |
| 25,000 | 92.8% | 75.1% | 74.2% | 51.1% |
| 30,000 | 93.0% | 75.1% | 74.4% | 50.7% |

The harder views cost the trained-on photographs three points for half the run, made back by the end. The exported model reads 92.17% top five and 72.06% first on the catalog test against 92.13% and 73.12% for the seventh step: a point of first place on rendered text. On photographs it never trained on it gains that back and more: the 840 final WhatFontIs images of held-out Google families, read against the Google references (`train.style photos`), 73.2% top five and 51.4% first against 70.2% and 48.1%; on the page's read across every catalog, 8,915 images with twin credit, 46.1% against 45.2% top five and 62.5% against 60.9% top twenty, the 5,935 final images 41.0% against 40.4%; on the 151 forum crops 46.4% against 44.4% top five and 22.5% against 21.2% first. It ships for the pictures people bring, and the rendered first place is the price ([photos](photos.md)).

Two reads changed with it, for both models alike. A row of a family the teacher finds indistinguishable from the true one now counts as right in every read (`twins.json`, written by `train.style twins`; `rankOf` in scripts/photos.mjs): by the teacher's distance, 87 of GitHub's 413 wrong first answers on the development photographs were clones of the truth, Debian's 29 of 91, Font Library's 14 of 144, and the credit is worth eight points of top five on those photographs. And the file-built catalogs carry each default face's twins across every catalog, so the page folds a family's copies in GitHub or Debian under one row; Google's catalog keeps its own twins only, since the page folds a pair when either side names the other and the default download need carry no ids it cannot use.

## Ninth step: the forum's pictures, Pangram Pangram, the manual fonts

`pangram-30k` continues `photo-30k` with the same recipe and more of the world in it. The inventory grew to 8,718 families and 24,171 faces: Pangram Pangram's 201 families (258 files, the web's variable fonts and the trial zips' static cuts, by the foundry's written permission of 2026-10-07), Paper Mono and the rest of `.data/manual`, and 66 Debian families at the versions Debian now publishes; the teacher was rebuilt over 28,603 faces, variable fonts instanced by weight. Pangram's families split by product page (`design` in the inventory; `open_role` hashes it), so a design's cuts and its variable twin never straddle the held-out line: six designs of 58 are held out, Frama, Playground, Right Didone, Right Sans, Right Slab and Valve, 31 families. The stored views grew with the DaFont forum: 8,630 lines of 1,157 training families cut from the identified requests' own pictures (`train.style_forum`, [photos.md](photos.md)), beside the 2,980 WhatFontIs photographs and the web screens repacked to 95,798 lines from 185,903 records; the capture share of each step's stored views, a quarter, now splits evenly between the kinds, photographs and forum lines on one side, screens on the other, so the many screens never crowd out the few photographs. Same teacher, learning rate 5e-4, 30,000 steps, `--photo 0.5`, selection on catalog validation; 7.2 hours, the process tree peaking at 20 GB.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 | 93.0% | 75.0% | 74.4% | 50.7% |
| 2,500 | 91.8% | 72.7% | 72.7% | 47.7% |
| 5,000 | 91.6% | 72.9% | 73.3% | 47.9% |
| 10,000 | 92.4% | 74.6% | 72.8% | 48.2% |
| 15,000 | 92.6% | 75.0% | 72.4% | 47.2% |
| 20,000 | 92.9% | 75.3% | 73.5% | 49.3% |
| 25,000 | 93.2% | 75.7% | 75.0% | 51.5% |
| 27,500 | 93.6% | 75.6% | 74.8% | 51.0% |
| 30,000 | 93.5% | 75.8% | 74.5% | 51.5% |

The selected checkpoint is step 27,500. The same dip and recovery as the eighth step, a point higher at the end on validation. The exported model reads 93.06% top five and 73.22% first on the catalog test against 92.17% and 72.06% for the eighth step: a point of each, on rendered text, from more fonts and more real pictures. On the pictures it never trained on: the 840 final WhatFontIs images of held-out Google families, read against the Google references (`train.style photos`, both exports against the rebuilt references and twins), 77.7% top five and 57.0% first against 76.5% and 55.1% for the eighth step; on the page's read across every catalog, the 8,955 final images with twin credit, 43.1% against 41.4% top five, 61.3% against 59.0% top twenty and 21.3% against 20.2% first; on the 5,546 held-out forum threads 17.5% against 17.2% top five and 9.9% against 9.2% first; on the 151 cropped forum requests 41.1% against 46.4% top five and 24.5% against 22.5% first; on the 2,253 held-out open queries 74.3% against 74.2% ([photos](photos.md)).

## Tenth step, rejected: cleaned views, circles, the model's own confusions

`clean-30k` continued `pangram-30k` with three changes aimed at the pictures people bring: half the streamed views went through the page's cleaner (`train.style_data.page_clean`, pixel for pixel `src/clean.mjs`, so the model learns what the page now sends), 6% of damaged views were set along a circle (`arc`), and each face's batch partners were its sixteen teacher neighbours and, as many again, the faces the model's own proxies put nearest it, refreshed at every check (`--confused`). Same teacher, learning rate 5e-4, 30,000 steps, `--photo 0.5`, selection on catalog validation; 15 hours, the GPU shared with the reads.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 (the ninth step) | 93.6% | 75.7% | 74.8% | 51.0% |
| 2,500 | 92.2% | 73.5% | 73.9% | 50.2% |
| 10,000 | 92.1% | 73.8% | 74.1% | 50.1% |
| 20,000 | 93.2% | 74.9% | 74.2% | 51.5% |
| 25,000 | 93.1% | 75.8% | 73.9% | 50.7% |
| 30,000 | 93.1% | 75.5% | 73.7% | 50.6% |

No check passed the start, so the selection kept the ninth step's weights and nothing ships from it. The dip and recovery match the eighth and ninth steps, but this run recovered half a point short on rendered text and a point short on the packed photographs, which are read raw and so cannot show what cleaned views buy. Two of its first attempts are kept beside it: one cleaned every view through a gate that took small text for texture (stopped), and one whose circle placement let a very wide line fill a worker's memory (killed by the 32 GB guard; the bow is now capped at a line and a half). What it leaves is the evidence that hard negatives from the model's own confusions do not move the rendered read in 30,000 steps from a converged model; the photographs need a read that cleans them to judge the cleaned views, and the next run should select on one.

The packed photographs now carry that read. `train.style_photos` packs each picture in colour as the page reads a crop (src/clean.mjs readings: as it stands, cleaned when it is not two-tone, a steep line turned), one sample a reading, and `evaluate` folds a picture's readings into one query, each family at its best score over them, the first line's cleaned reading speaking for it to the heads (`fold_readings`). The 2,980 development pictures pack as 5,770 readings, the 840 final as 1,623; the frozen absent slice keeps its pictures. On that read the exported models stand closer than the raw read had them: the ninth step 85.0% top five and 64.6% first on the final pictures, the eighth 84.8% and 63.7% (raw: 77.7% and 57.0% against 76.5% and 55.1%); on the development pictures 84.3% and 61.0% against 83.2% and 59.0%. Every check of a run tracks this read from here on, and a run aimed at photographs should select on it.

## Eleventh step: cleaned views alone

`clean-10k` continues `pangram-30k` with one of the tenth step's three changes, half the views through the page's cleaner (`--clean 0.5`), at a tenth of its learning rate, 5e-5, for 10,000 steps with a check every 1,000: the recipe that recovered the 64-number fold with interest. No circles, no confusion partners; same teacher, `--photo 0.5`, selection on catalog validation. The first run judged on the photographs as the page reads them, and on the references with the cover line.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 (the ninth step) | 93.4% | 75.7% | 82.0% | 55.5% |
| 1,000 | 92.7% | 74.9% | 81.1% | 54.9% |
| 2,000 | 92.4% | 74.9% | 81.1% | 54.5% |
| 3,000 | 92.8% | 75.1% | 81.5% | 55.3% |
| 4,000 | 92.6% | 74.6% | 81.1% | 55.2% |
| 5,000 | 92.6% | 74.8% | 81.2% | 53.7% |
| 6,000 | 92.5% | 74.9% | 81.6% | 54.9% |
| 7,000 | 92.4% | 74.9% | 82.0% | 55.4% |
| 8,000 | 92.5% | 75.2% | 81.7% | 55.9% |
| 9,000 | 92.5% | 75.1% | 81.5% | 55.4% |
| 10,000 | 92.7% | 75.4% | 81.9% | 55.6% |

No check passed the start on validation, so the selection kept the ninth step's weights and nothing ships. The lower learning rate shallowed the dip (a point, against a point and a half at 5e-4) and shortened it (the bottom at 2,000), but 10,000 steps did not climb back: validation ended seven tenths under the start, and the photographs, read as the page reads them, never left half a point of theirs, first place four tenths above at 8,000 and a tenth above at the end. Cleaned views alone, then, cost rendered text a little and buy the photographs nothing a cleaned read can see: the model already reads a cleaned crop as well as it reads the raw one, which is what the eighth and ninth steps' photographed views taught it. The run took 8.7 hours on a machine shared with other work. What remains of the tenth step's recipe to try alone is the circle-set text, whose target, lettering on a curve, no read measures yet.

## Twelfth step: the view pairs, at a fifth of their weight

`views-10k` continues `pangram-30k` with the view loss on (`--pairs 0.2`; `plan` then draws a face's two views across cases and often scripts): a view's positives are the batch's other views of its face or a twin, every other view a negative, the comparison retrieval makes between a crop and a reference line. The loss was tried once at full weight on the early convolutional model and taught case at the cost of everything else ([second step](#second-step-longer-then-wider)); the current model's text dependence is measured, first place 43.8% against fixed reference lines and 61.7% against references set in the crop's own words ([photos.md](photos.md)), and DaFont's rows, seven forum answers in ten, are one line each. Learning rate 5e-5, 10,000 steps, check every 1,000, `--photo 0.5`, selection on catalog validation.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 (the ninth step) | 93.4% | 75.7% | 82.0% | 55.6% |
| 1,000 | 93.1% | 75.4% | 81.5% | 54.5% |
| 2,000 | 93.1% | 75.5% | 80.8% | 54.4% |
| 3,000 | 93.2% | 75.8% | 82.4% | 56.4% |

The first attempt stopped past step 3,000: the view pairs couple the batch's views, so the batch was embedded whole instead of in the usual shares, and a wide batch ran the device out of memory (13.6 GB of 16) on a machine shared with other work. The loop now embeds the whole batch once without gradients as a bank, and each share's views are compared with it, at a share's memory; the run continues as `views-shares-10k`, which held the device at 4.6 to 4.8 GB through its 10,000 steps.

| Step | Validation top-5 | First | Photographs top-5 | First |
|---|---:|---:|---:|---:|
| 0 (the ninth step) | 93.4% | 75.7% | 82.0% | 55.5% |
| 1,000 | 93.1% | 76.0% | 81.4% | 54.9% |
| 2,000 | 93.2% | 75.7% | 80.6% | 53.6% |
| 3,000 | 93.1% | 75.9% | 82.0% | 55.6% |
| 5,000 | 93.3% | 75.7% | 81.7% | 55.8% |
| 7,000 | 93.2% | 75.5% | 82.0% | 55.8% |
| 9,000 | 93.3% | 76.1% | 81.9% | 56.4% |
| 10,000 | 93.2% | 75.9% | 81.4% | 55.0% |

No check passed the start on validation, so nothing ships. The view pairs at this weight are the cheapest change tried on the converged model, a tenth to a third of a point of validation against a point for the cleaned views, and from 5,000 on the photographs' first place sat above the start, nine tenths above at 9,000; their top five did not. What the run could not show is the read it was for, the forum threads and their one-line DaFont rows, because only a checkpoint that passes the selection is saved: a run aimed at a read the training cannot evaluate should keep every checkpoint, so the target read can judge them after. Three of the tenth step's changes and this one are now measured alone on the ninth step's model, and none passes it on rendered text; what moved the reads this cycle were the references and the line finder, not the weights.

## Thirteenth step, a probe: style across glyphs, and the forum's answers

What the model should read is a face's style, whatever glyphs show it. Two reads now say how far it is from that, with nothing but the glyphs changed (`train.style cross_read`): capitals against lowercase references, 70.0% in the top five; Latin references and a query in the family's other script, 37.2%; a line of eight digits against letters, 47.6%; a line of punctuation against letters, 24.1% (`train.style_marks`: 1,968 and 1,961 validation families, FreeType, 48 px, clean). The training text explains the last two: the letter pools hold no digit, so the generator's share of digits never fired, and no line ever held a mark.

`probe-style` ran 2,500 steps from `pangram-30k` with four changes: lines of digits and punctuation as a face's second view (`--marks .3`), 32 views a step from DaFont's forum threads and the previews that answered them, 9,405 of those faces as classes of their own (`--answers 32`), the view pairs with look-alikes set in the same letters, size and damage (`--pairs .3 --matched`), and the teacher at three times its weight (`--distill 3`), learning rate 1e-4. The start and the end on the same queries, with an exact sign test over the queries that changed:

| Top five | Queries | Start | Step 2,500 | Gained | Lost | p |
|---|---:|---:|---:|---:|---:|---:|
| Capitals to lowercase | 3,946 | 70.1% | 70.1% | 98 | 98 | 1.00 |
| Latin to another script | 871 | 37.2% | 38.0% | 23 | 16 | 0.34 |
| Letters to digits | 1,968 | 47.6% | 48.8% | 84 | 60 | 0.06 |
| Letters to punctuation | 1,961 | 24.1% | 25.7% | 108 | 77 | 0.03 |
| DaFont requests among 20,000 previews | 2,782 | 27.2% | 27.9% | 85 | 64 | 0.10 |

Catalog validation fell from 93.4% to 92.5% and the development photographs from 82.0% to 80.5%, the dip every continued run shows. One read in five under 0.05 is what five reads can give by chance, and a point is not the size of the gap. The recipe does not earn a full run. It was a probe, a twelfth of one: it shows the direction is not wrong, not where 30,000 steps would end.

A batch is taken in shares, and `--cut` now sets how many: 192 views in two shares held 13 GB on the device, in four 4.7 GB, at 1.9 to 2.2 seconds a step against 1.6 on the same shared machine.

## Fourteenth step: training on use

Every step before this one showed the model drawn letters, a small share of them damaged or photographed, and pulled two views of a face together. What the page is asked is another thing: which font, of a hundred thousand, a button on a website is set in. `use-3k` continues `pangram-30k` on that question itself (`train/style_use.py`). A batch is 160 real pictures whose font is known, drawn by the root of how often their font was met: website lines at one pixel to the point (35%) and two (15%), the forum's answered requests (32%), photographs (18%); 126,466 pictures in all, every one from a development site, thread or photograph. Each is ranked as the page ranks it, by the votes of the catalogs' rows and use ([Use](#use)), and the loss is the share of the vote its font did not get.

Two things keep the model where the catalogs need it. The drawn rows do not move, so a picture is pulled to its font's letters and not the letters to the picture; and 96 clean reference lines a step are held where `pangram-30k` puts them (`--hold 15`). The development pictures are split in two by where they came from, and a picture is ranked among the drawn rows and the other half's pictures, which stand for the rows learned from use, so none finds itself or its neighbour from the same site.

Adobe's previews and the foundries' specimens take no part: a catalog's rows train only where its fonts' licence or the ledger's decision lets them ([foundries.json](foundries.json), `trains` in `scripts/use-set.mjs`). They are ranked against when a step is chosen, as on the page, and nothing is learned from them.

Learning rate 2e-4 falling to nothing over 3,000 steps, a check every 500 on held-out pictures the reports below do not read: 2,266 website lines, 276 Retina lines, 2,097 forum requests, 1,280 photographs, and 2,000 renders of the catalog benchmark's validation. First and top five, in Popular, photographs in All:

| Step | Websites | Retina | Forum requests | Photographs | Renders |
|---|---:|---:|---:|---:|---:|
| 0 (the ninth step) | 64.6 / 84.9% | 68.5 / 87.3% | 20.5 / 34.6% | 27.6 / 50.0% | 67.0 / 85.2% |
| 500 | 64.5 / 85.9% | 73.6 / 88.4% | 22.2 / 36.2% | 27.3 / 51.7% | 66.7 / 85.3% |
| 1,000 | 65.3 / 86.1% | 73.9 / 88.8% | 23.1 / 37.2% | 28.3 / 52.2% | 66.0 / 85.2% |
| 1,500 | 66.5 / 86.4% | 72.5 / 89.5% | 23.7 / 37.4% | 27.0 / 52.0% | 66.6 / 85.9% |
| 2,000 | 66.1 / 86.5% | 73.2 / 90.6% | 24.0 / 37.2% | 27.1 / 52.1% | 66.8 / 85.8% |
| 2,500 | 66.0 / 86.4% | 72.1 / 90.2% | 23.7 / 37.3% | 28.2 / 51.9% | 67.0 / 85.8% |
| 3,000 | 66.1 / 86.1% | 72.5 / 90.2% | 23.7 / 37.5% | 27.2 / 52.0% | 67.0 / 85.9% |

From step 1,500 on the checks differ by less than the sets can tell apart, so the last step ships, not the best-looking one. Against the ninth step it gives websites 1.5 points of first place and 1.2 in the top five, Retina lines 4.0 and 2.9, forum requests 3.2 and 2.9, photographs 2.0 in the top five, a little under in first place, and the clean renders keep theirs: the first change to the model since the ninth step that passes, and it came from the question, not from more of the old one.

Two things the run taught. The first attempts at it learned from Adobe's rows and the foundries' by an oversight; they were stopped and never shipped, and leaving those rows out cost nothing at step 500 (websites 85.9% in the top five without them, 85.6% with). And the learned rows' weight, tried again on the model it made, stays what it was trained with ([Use](#use)).

## Other rasterizers, and 12 px

Queries and references both come from Chromium on macOS. `scripts/style-bench-engines.mjs` renders the catalog validation queries through Playwright's WebKit (Safari's engine) and Firefox, and through Chromium at 12 px, packed as benchmarks of their own; the 64-number model against the same Chromium references:

| Validation queries rendered by | Top-5 | First | Clean | Degraded | 16 px | 24 px | 48 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chromium 151 | 92.6% | 75.1% | 94.1% | 89.1% | 83.9% | 93.0% | 95.4% |
| WebKit 26.5 | 91.8% | 74.6% | 93.6% | 87.5% | 82.4% | 93.3% | 95.0% |
| Firefox 153 | 92.2% | 74.7% | 94.0% | 88.0% | 83.5% | 93.2% | 94.7% |
| Chromium 151, every query at 12 px | 56.7% | 36.1% | 72.6% | 18.3% | | | |

The 64-number student (`student-30k`), same queries and references:

| Validation queries rendered by | Top-5 | First | Clean | Degraded | 16 px | 24 px | 48 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chromium 151 | 90.3% | 70.1% | 92.1% | 85.9% | 80.1% | 92.5% | 94.2% |
| WebKit 26.5 | 89.8% | 69.6% | 91.6% | 85.4% | 78.1% | 92.5% | 93.6% |
| Firefox 153 | 90.5% | 70.0% | 92.0% | 86.8% | 81.1% | 92.4% | 94.1% |
| Chromium 151, every query at 12 px | 52.4% | 30.0% | 66.0% | 19.6% |  |  |  |

The sixth step (`open-30k`):

| Validation queries rendered by | Top-5 | First | Clean | Degraded | 16 px | 24 px | 48 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chromium 151 | 91.6% | 71.8% | 93.4% | 87.4% | 81.4% | 93.7% | 94.3% |
| WebKit 26.5 | 91.3% | 72.4% | 93.1% | 86.7% | 81.5% | 93.9% | 93.6% |
| Firefox 153 | 91.8% | 72.2% | 93.3% | 88.0% | 81.5% | 94.1% | 94.8% |
| Chromium 151, every query at 12 px | 54.0% | 31.5% | 67.1% | 22.3% |  |  |  |

The seventh step (`open2-30k`):

| Validation queries rendered by | Top-5 | First | Clean | Degraded | 16 px | 24 px | 48 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chromium 151 | 92.0% | 73.4% | 94.1% | 87.0% | 80.9% | 94.3% | 95.5% |
| WebKit 26.5 | 91.7% | 73.5% | 93.7% | 86.7% | 80.3% | 93.8% | 94.8% |
| Firefox 153 | 92.4% | 73.3% | 94.2% | 88.1% | 82.0% | 94.4% | 95.5% |
| Chromium 151, every query at 12 px | 54.6% | 32.6% | 68.2% | 21.8% |  |  |  |

The shipped model (`use-3k`, [reads](style-reads.json)):

| Validation queries rendered by | Top-5 | First | Clean | Degraded | 16 px | 24 px | 48 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chromium 151 | 93.0% | 74.7% | 94.8% | 88.4% | 83.7% | 94.7% | 96.4% |
| WebKit 26.5 | 92.5% | 75.0% | 94.5% | 87.8% | 83.0% | 94.7% | 96.4% |
| Firefox 153 | 93.1% | 75.0% | 94.8% | 89.0% | 83.9% | 95.1% | 96.6% |
| Chromium 151, every query at 12 px | 58.5% | 36.0% | 73.2% | 22.9% |  |  |  |

The ninth step's model (`pangram-30k`) read 93.3% and 75.1% on Chromium, 92.3% and 75.1% on WebKit, 93.3% and 75.4% on Firefox, 58.7% and 36.5% at 12 px: training on use, which asks for the fonts people meet, cost this read of every font alike a third of a point, and a point and a half at 16 px. The eighth read 92.1% and 73.9% on Chromium, 91.8% and 73.6% on WebKit, 91.9% and 74.0% on Firefox, 55.4% and 33.0% at 12 px: the ninth gains a point or more everywhere, two and a half at 16 px, and three at 12 px.

Another rasterizer costs under a point. Twelve-pixel text is the floor: six-pixel x-heights keep 73% of clean crops in the top five, and next to nothing once such a crop is also shrunk and JPEG-compressed. A pixel ratio of 2 changes nothing here: the canvas is drawn at device pixels, so 16 CSS px at ratio 2 is the 32 px row. Windows ClearType and phones remain unmeasured.

## Other catalogs

Read with the model before the shipped one (`pangram-30k`): the read is bound to the inventory of open fonts as it stood then, which has grown since. The catalogs besides Google Fonts hold families the model never trained on, so they are the held-out read. `train.style_open` renders the default face of every such family the file-built catalogs index, in lower and title case at the catalog benchmark's sizes with one degraded copy of the first, through the frozen Chromium renderer; each query searches every shipped catalog at once, the page's All, and counts only the exact family, since twins are not known across catalogs ([report](style-open.json)). Since the sixth step trains on nine open families in ten, the read takes the held-out tenth (`--held-out`): 110,752 families in the search, 2,160 queries of 720 families never trained on. Google Fonts validation queries take the same search for comparison:

| Latin queries | Queries | Top-5 | First |
|---|---:|---:|---:|
| Held-out open families, all | 2,253 | 74.0% | 49.2% |
| Held-out open families, clean | 1,502 | 78.2% | 52.4% |
| Held-out open families, degraded | 751 | 65.8% | 42.7% |
| Google Fonts validation, same search | 5,919 | 71.1% | 47.9% |

The catalogs now index every named instance of a variable font (198,581 rows, 11,000 more than 0.4.0 searched), and a variable family's query is its instance nearest Regular rather than its file's default: 0.4.0 read 74.3% and 49.8% here (78.5% and 52.9% clean, 65.9% and 43.7% degraded; 71.3% and 48.3% on Google's validation). The weights the catalogs gained crowd these one-face queries by under a point, the price of finding the bold and italic cuts photographs show ([photos](photos.md#pangram-pangrams-own-pictures)). The eighth step read 74.2% and 49.8% on the 2,160 queries of its held-out families.

The shipped student, which trained on no open family, read 77.3% and 54.8% on all 3,563 open families against 77.4% and 55.1% for Google's across the four file-built catalogs (5,783 families), and 73.8% and 50.2% against 73.1% and 49.8% once DaFont and Adobe Fonts shipped (45,542 families): the sixth step 72.3% against 71.7% at 55,428 families, and the seventh 72.2% against 70.6% at 110,543: each widening of the search costs both seen and unseen families alike, and at 110,000 families a family the model never saw is found more often than one it trained on, by three points with the eighth step.

By source, the larger ones and the ones that stand out:

| Source | Queries | Top-5 | First |
|---|---:|---:|---:|
| GitHub | 1,095 | 73.6% | 46.4% |
| Debian | 594 | 74.2% | 50.5% |
| Font Library | 327 | 71.3% | 52.0% |
| Pangram Pangram, six designs held out | 93 | 86.0% | 54.8% |
| Uncut | 27 | 81.5% | 70.4% |
| Fontshare | 24 | 83.3% | 66.7% |
| Velvetyne | 15 | 86.7% | 73.3% |
| Use & Modify | 15 | 100.0% | 73.3% |
| Luuse | 15 | 86.7% | 80.0% |
| Fontsource | 12 | 66.7% | 33.3% |

The exact-family rule gives no credit to a clone: TeX Gyre and URW base 35 are the Times, Helvetica, Palatino and Bookman designs that Liberation, Arimo, Tinos and their kin in the other catalogs also draw, so the right name is one of several right answers the rule counts as wrong. The teacher now spans every collected face, so twins across catalogs are computable; wiring them into this read is next.

## By requirement

`train.style breakdown` splits the catalog benchmark's test queries, every family on text never trained on, by the requirements ([report](style-breakdown.json)), with the same script-aware search and twin credit; the figures are the shipped model's (`use-3k`), ranked as the page ranks since use counts ([below](#use)). Whole, 90.2% in the top five and 65.3% first; by likeness alone the same model read 92.9% and 73.2%, and the benchmark asks for every family equally often, where the page is asked for some far more.

Decorative styles are the easy ones: slab geometric 100% (153 queries), serif didone 100% (206), slab humanist 96.9%, theme blackletter 100%, slab clarendon 97%; display 96.3% and handwriting 95.5% as categories. Plain text faces are the hard ones, because many of them look alike and the best known of them comes first: sans geometric 83.6%, sans grotesque 83.1%, sans neo-grotesque 85.8%, sans humanist 86.4%, serif transitional 89.4%, sans serif overall 85.5%. So a collected catalog of brush or script faces needs coverage, not training.

Length matters as expected: 88% at 5–7 characters, 92.7% at 8–10. Latin reads 90.8%, other scripts 84.2% on their own letters, Chinese 59.8% (388 queries).

The shipped catalog holds every case and script of a face, which hides how little style crosses between letterforms. With one kind of reference removed for every family:

| Query | References kept | Top-5 | With every reference |
|---|---|---:|---:|
| Capitals | lowercase only | 60.3% | 91.0% |
| Lowercase | capitals only | 67.2% | 90.0% |
| Other scripts | Latin only | 55.8% | 84.2% |
| Chinese | Latin only | 37.4% | 59.8% |

A catalog built from one case or from Latin alone, like most collected previews, finds capitals, other scripts and Chinese far less often. Style transfer across case and script is still the next thing to train.

## Catalog

The Google Fonts catalog lists every face: 8,132 entries with 26,459 vectors (lowercase, uppercase and each script), each the average of its lines drawn at 16, 24 and 48 px by Chromium (249,162 lines in all), a style name (Thin to Black, Italic), script coverage, and, on default faces, per-script twins: families whose letters in that script are closer than the median distance between two renders of one face (0.0083 since the teacher was rebuilt over every collected face); Google's faces list Google twins only, the file-built catalogs' theirs across every catalog. Encoder (511,867 bytes, 6-bit weights with heads for 158 scripts), catalog (3,592,862, 4-bit vectors of 64 numbers) and required modules total 4,160,576 bytes, 1.24 MB with gzip and 1.05 MB with Brotli ([runtime check](style-runtime.json)); CPU and Metal agree with PyTorch within 4.1e-07, and a whole match takes 15 to 60 ms on Metal by the machine's load and 1.1 s on the CPU in Chromium, and 1 to 1.7 s in Node by the crop's size. DaFont's catalog adds 5.7 MB with gzip (96,212 faces, one a family, 30 MB raw: names, links and ids are most of it), Adobe Fonts 0.84 MB (21,816 rows for 4,788 faces), GitHub 0.95 MB (10,873 faces of 3,565 families, its twins across catalogs 1.4 MB of the raw file), Debian 0.35 MB, Font Library 0.32 MB, WhatFontIs 0.03 MB (226 faces, three rows each) and Other 0.17 MB (575 families); the page's All is about 9.6 MB, a third of a megabyte of it the twins the page folds by, and a photograph matched against its 187,078 rows takes 102 ms on Metal.

The page shows one row per family. Kinds of one family that are twins in the crop's script, one name holding the other's first word, fold into one row, named by the member whose name sits inside the others (IBM Plex Sans KR and Arabic under IBM Plex Sans), scored by its best member and listing the rest; a different font that borrows the letters, like Parastoo with Lora's Latin or Anuphan with IBM Plex Sans's, keeps its own row; the saved result keeps every family. Twins are judged per script because shared Latin letters say nothing about the rest: Noto Sans Arabic and Noto Kufi Arabic are Latin twins but different Arabic designs. The display threshold is looser than the benchmark's median twins on purpose: a fold hides nothing, since folded names stay listed, while accuracy credits only the stricter pairs.

DaFont's catalog is built from the site's own preview pictures, one line a face. The collector fetched three lines a face in the ninth step's cycle, and the catalog compiled from them was read beside the one-line catalog with the model fixed: on the forum threads it read 19.3% top five against 17.5%, on the final photographs 41.8% against 43.1% (DaFont's own answers 32.4% against 30.4%, Google's 49.8% against 51.0%), on Halford's requests 39.1% against 41.1%, for 4.2 MB more gzipped (9.9 MB against 5.8). The one-line catalog ships; the three-line compile stays under `.data/catalogs-aside` for the next model, and the preview preparation now skips a face's line that is blank (a font without digits) and says how many.

**The cover line.** A specimen's cover is two letters of both cases, "Aa", and a two-glyph crop matches neither case line of a dozen letters: on Pangram Pangram's 206 covers the design was in the first ten 46.1% of the time among every catalog. Since 0.4.2 every face with both cases carries a third Latin row, the cover line "Aa" drawn at the three sizes as the case lines are (`SHORT` in train/style_catalog.py and src/references.mjs, `Latn-mixed`), in the Google catalog, the file-built catalogs and the browser's own My fonts alike. Measured first with the row in Pangram's catalog alone, the covers read 98.1% in the first ten and 75.7% first, the tallest lines of all its pictures 62.4% from 47.1%, lines that are not covers 48.3% from 46.5% ([photos.md](photos.md), Next). With the row in every catalog, Google's included, the reads of single lines hold or gain: the 151 forum crops 48.3% to 50.3% top five and 27.2% to 28.5% first, the 5,546 forum threads 18.7% to 18.8%, the final photographs 49.2% as before, the same-text read and the finder set unchanged; on the catalog test the row costs 0.07 points of top five (92.99% against 93.06%). On Pangram Pangram's pictures the gain stands with every catalog's rows in the race: whole pictures 47.5% to 63.4% in the first ten, the tallest lines 47.1% to 62.1%, the covers 97.1% and 61.2% first, 56 of 58 designs found from some picture. The held-out web screens read 29.1% as before and the Commons photographs 4.5%.

## Digits

A catalog knew a font by its letters alone, and a price, a date or a phone number holds none. Since the thirteenth step's probe showed what the gap costs, each face that draws all ten digits has one more row, the line "0123456789" at the three reference sizes (`DIGITS` in train/style_catalog.py and src/references.mjs): 8,135 of Google's 8,186 faces and 26,599 of the 31,773 in the other file-built catalogs, most of the rest lacking a digit. Catalogs built from pictures of a site's own words (DaFont, Adobe Fonts, Latinotype, WhatFontIs) have none to add. The letter rows are byte for byte as they were.

Lines of eight digits, and of punctuation, in the validation families (`train.style_reads`, [report](style-reads.json)), by likeness alone, the fonts of every script the crop may be in searched:

| Top five / first | Queries | Without the digit line | With it |
|---|---:|---:|---:|
| Digits alone | 1,991 | 43.9% / 24.9% | 83.5% / 59.3% |
| Punctuation alone | 1,982 | 26.9% / 15.6% | 28.8% / 15.4% |
| The catalog benchmark's validation lines, letters | 6,852 | 93.4% / 75.2% | 93.0% / 74.7% |

Half a point on letters is the price: a row more for every face is a row more that can be wrongly nearest.

The line reader learned digits with them ([reader.md](reader.md)): before, it read no digit line right, so the second stage set the shortlist in the wrong text.

## Use

Two fonts that look alike in a crop are not equally likely to be the one on the page. Ranked by its nearest row alone among a hundred thousand families, Helvetica lost its own crops to fonts few have met. Five changes, none touching the model, answer that.

**Use counts where a crop leaves doubt.** `scripts/popularity.mjs` gives each family a level from 0 to 13: the whole doublings of its share of use above one in 100,000, its share being the mean of two, the sites its text was drawn on (32,214 development sites of the web screens, [photos.md](photos.md#web-screens)) and the forum answers that named it (87,233 development threads). The ranking adds to a family's votes a twenty-second of the doubt for each level, the doubt being what the best likeness leaves below 1, at most 0.1 (`matchReadings`, src/catalog.mjs). A near-perfect match leaves almost none, so a clear crop of a rare font still names it. The sites were drawn on a Mac; where a Mac draws San Francisco, Times or Courier, Windows draws Segoe UI, Times New Roman or Courier New, and such a site counts for both. A name DaFont shares with another catalog is counted once for each when a line of the two looks otherwise (cosine under .6): DaFont's own takes the answers that linked to it, its namesake the rest.

**Rows learned from use.** A reference is drawn clean, black on white; on a page the same font is fourteen pixels tall, grey on blue and hinted, and on a poster bent and outlined. `scripts/learned.mjs` takes a font's pictures from three places, none of them ever read in a test: the development sites, as a plain screen shows them and as a Retina one does, six lines of a font from one site at most, and only pictures that show their line ([photos.md](photos.md#popular-fonts)); the development forum threads, each by the answer the asker accepted, and the specimens in Wikipedia's articles on typefaces. Their centres, one for every two pictures and 300 at most, join the font's rows: 52,646 rows from 103,009 pictures. A thread's line was cut by a machine, so a picture under .55 from every row of its font is left out. A font once in Seen in use stays there, whatever the next model makes of its pictures: its threads count from .45, its two most alike where none does. Learned rows count a fiftieth less than drawn ones. Where only DaFont holds the name of a font websites draw, and DaFont's looks nothing like it, the two are told apart: TikTok Text is not DaFont's Tiktok, nor 38 more (`namesakes`, [drawn-names.json](drawn-names.json)). A font no catalog holds, met in two places or shown by one article, is learned the same way: 2,527 families make a catalog of their own, Seen in use (`in-use`): a name, its weights and those centres, nothing of a file.

**Votes.** One row near a crop may be chance; several of one font seldom are. Each row votes for its family, e-fold less for every fortieth its cosine falls short of 1, and the families rank by their votes: the log-sum-exp of a family's likenesses in place of their maximum. A family of forty cuts has hundreds of rows, PP Neue Corp 980, and by number alone outvoted the font a crop showed: past four, a family's drawn rows count together as the root of how many they are. The score a match shows stays the cosine of its nearest row.

**One typeface, one family.** A source that sells or stores a typeface by its cuts split it: Gilroy-Bold beside Gilroy, DM Sans 24pt beside DM Sans, Acumin Variable beside Acumin, Circular Std for LL Circular. They are one family now, every face kept.

**Every script a crop may be in.** The search used to keep the fonts of the one script the model thought likeliest; digits, which every script shares, could read as Cyrillic and hide every font that draws Latin alone. It keeps now the fonts of each script given a twentieth or more, and a font is matched in the scripts it is met in, so Hiragino, indexed by its Latin letters, is found by its kana.

**Lines.** A crop of several lines is most often one font, and each line adds what it knows: the lines' votes are multiplied, each line's readings taken by the better, and use, known before any line, counts once. A font one line gives no votes is held at 0.8% of that line's best, not ruled out, for a crop may hold two fonts. Only lines of comparable size are read, seven tenths of the tallest and half as wide as the widest: of the 590 held-out forum and website crops read in three ways or more, boxes round one line of text, 452 had been cut into several, the rest of them pieces of a neighbour or of a letter; 176 still are. Measured on held-out pictures outside the reported ones, first and top five, each family by its best line before, the lines together now:

| | Pictures | Best line | Lines together |
|---|---:|---:|---:|
| Two lines of one font, from one website | 288 | 44.8 / 66.3% | 49.3 / 74.3% |
| Two lines of two fonts, either found | 301 | 60.1 / 81.7% | 52.8 / 80.4% |
| Forum requests cut into several lines | 384 | 14.8 / 26.6% | 18.8 / 28.6% |
| Website lines cut into several | 68 | 26.5 / 41.2% | 25.0 / 35.3% |

Two fonts in one crop is the price: crop one of them.

**Popular.** The page opens with the families people meet: Google Fonts, every other family of level 2 and up, and, at that level at least, the classics of [classics.json](classics.json), 408 typefaces by hand, and those foundries and designers showed in the last months (`scripts/watch.mjs`), where a catalog holds them: 8,482 families in all, 5.0 MB with the model where All is 14. On websites it finds what All finds.

What each part gives, on 2,400 website lines and 2,400 forum requests of held-out sites and threads, none of them among the ones [photos.md](photos.md#popular-fonts) reports, and on 2,400 rendered crops, where every Google family is asked for equally often; in Popular, every line of the table over the same catalogs, a font in several of them counted as one; read before pictures that do not show their line were left out, and before the lines of a crop were taken together:

| First / top five | Websites | Forum requests | Rendered crops |
|---|---:|---:|---:|
| The nearest row, no use | 42.6 / 63.2% | 17.0 / 27.7% | 71.0 / 90.2% |
| The nearest row, use at an eighteenth, as first released | 47.7 / 69.0% | 16.4 / 27.8% | 66.9 / 87.1% |
| Votes, every row alike, no use | 45.8 / 65.5% | 16.2 / 27.8% | 71.9 / 90.0% |
| Votes, every row alike, use at a twenty-eighth | 49.5 / 70.1% | 17.4 / 28.4% | 69.2 / 87.9% |
| Votes, drawn rows by their root, no use | 49.0 / 68.9% | 18.2 / 29.6% | 72.0 / 89.9% |
| Votes, drawn rows by their root, use at a twenty-eighth | 51.6 / 71.3% | 18.3 / 30.2% | 68.6 / 87.5% |
| The same, use at a twenty-second (shipped) | 52.6 / 71.5% | 18.5 / 30.1% | 67.1 / 86.5% |
| The same, use at a fifteenth | 51.8 / 70.8% | 18.5 / 30.3% | 64.2 / 84.4% |

**The price is real.** Use takes five points of first place from rendered crops, where a rare family is asked for as often as Roboto, and gives three and a half to websites. The page is for the fonts people ask about, and there the same weight gains. The constants were chosen on these same pictures, so the table is a little kind to the shipped row; photos.md's pictures had no part in choosing these. The benchmark tables above this section, read by likeness alone, stand for the model, not for the ranking.

Tried and left out, on the same pictures:

- A correction for every family, fitted on 100,899 development pictures so that each is named as often as it is met: forum requests +3 first and +2 in the top five, websites a point lower first and two and a half in the top five, rendered crops twelve points lower first. It learns which fonts are asked for, which use already says, at the cost of the rest.
- Only a family's two to twenty-four nearest rows voting: no better than all of them.
- A family's learned rows, like its drawn ones, counting less the more there are (by the power 0.15 to 0.5 past four), and use from a fifteenth to a twenty-eighth, on the fourteenth step's model: photographs gain up to two points in the top five and rendered crops up to four in first place, websites lose up to three in the top five and forum requests up to one. At the mildest the sets are level, and the rule stays as it is.
- Copies of a font in several catalogs voting together: within half a point.
- A 64 × 64 linear map over the model's output, fitted on the development pictures: websites +2 in the top five, forum +3, rendered crops -3.
- Drawn rows moved by training, or a map for the crop's side alone: nothing.

## Crop edges

Two things at a crop's edge changed the answer; preparation (`src/prepare.mjs`, `src/input.mjs`, `src/line.mjs`) now removes both.

- **A border caught in the crop.** A UI line along an edge counted as text: it shrank the letters in the model's input and, when faint, set their contrast, so Josefin Sans Light read as ExtraLight. Preparation now ignores a line that lies along an edge (at most two pixels in), is one to three pixels thick, inks 90% of its length, has background between it and the text (other borders aside) and runs past the text at both ends. Drawn onto 941 benchmark renders with 4 and 8 pixel margins, a black, gray or faint line on any side, on the edge or one pixel in, now prepares exactly as the render without it every time, and a box one pixel inside the crop 99.1–100% of the time; before, never. Letters never qualify: on 74,224 renders cropped exactly to their ink, clean and inverted, the rule changes nothing. A Devanagari headline fails the background test, since its stems hang from it; a tight crop's l or h fails the run-past test.
- **A crop that touches the text.** Preparation keeps one pixel of background around the text, which a touching crop does not have, so its letters came out 4–10% larger than in any training view. Such a crop is now framed in two pixels of its own background first. On catalog validation cropped to the ink, the whole-catalog model (`catalog-30k`, not yet shipped) went from 88.48% to 90.00% twin top-five and from 4.4 to 3.6 mean weight error (CSS weight units), against 90.83% and 3.5 with margins. What remains is the degradation applied after cropping and the background estimate: the median of the crop's outer ring leaves the paper when text covers half of that ring, as in 5% of crops cut exactly to the ink.

Every stored benchmark render prepares byte-for-byte as before (bench, catalog and sketch packs), so each manifest's pins moved with the evidence in its `repins`.

## Quantization

`catalog-30k` on catalog validation, weights or catalog vectors rounded per row to b bits (twin top-five / twin top-one):

| Bits | Encoder weights | Catalog vectors |
|---|---:|---:|
| float | 90.78 / 72.02 | 90.78 / 72.02 |
| 8 (shipped) | 90.54 / 72.01 | 90.76 / 71.89 |
| 6 | 90.38 / 72.02 | 90.85 / 71.89 |
| 5 | 87.93 / 68.62 | |
| 4 | 76.43 / 53.24 | 90.78 / 71.89 |

Weights hold at 6 bits and break at 5. Catalog vectors lose nothing measurable at 4 bits, and they are 3.3 MB of the Google catalog's 3.5 MB gzipped download.

The shipped model's rows, read the same way on catalog validation ([reads](style-reads.json)): float rows 93.0 / 74.7, the shipped 4-bit rows 92.6 / 72.9. The seventh step lost two points of first place to 4 bits (92.0 / 73.4 against 91.5 / 71.1), so both readers now take 6-bit rows (`int6-base64`, `train.style catalog --bits 6`) for a model that needs them; the eighth lost four tenths, the ninth six, and both shipped at 4; the fourteenth loses 1.8 points of first place and ships at 4 as well, six bits not yet tried on the pictures people bring. Product quantization, the rows cut into subvectors each replaced by the nearest of 256 k-means centroids, is not a way down from there: 16 subvectors of 4 numbers (16 bytes a row, half the 4-bit row) read 91.2 / 69.0, and 8 subvectors of 8 numbers (8 bytes) 82.8 / 53.5.

Below 6 bits, rounding per row breaks but clustering does not: with 16 shared values per layer and the codebooks retrained (`train.ten_model.cluster_values`, `Clustered`; the fifth step), the separable student keeps all but 1.1 points at 4 bits.

So the exporters now write 6-bit weights (`train.ten_model.export(bits=6)`, a `bits` field per layer) and 4-bit catalog vectors (`int4-base64`, 64 bytes a row), and both readers still take the 8-bit files. Reported accuracy now comes from the exported encoder, which the page runs, and the catalog is built with it: the float checkpoint scored 0.24 points above the shipped 8-bit model on this set.

## Limits and negative results

- **Hand drawings do not work.** On the synthetic sketch slice the deployed model puts the drawn font in the top five 5% of the time, and 39% of its answers share the drawing's category (chance is about 28%). Two fine-tunes did not help: training sketch views on identity (8% of views) left development accuracy 1.7 points lower and sketch results unchanged; training them on a broad style target (25%) cost 4.8 points and lowered sketch category agreement to 33%. Both runs were stopped; the second is kept in `.data/style/rejected-sketch-style-target`, the first was overwritten. A real drawing set, and a category-level target, come first.
- **Other rasterizers are unmeasured.** Queries and references share Chromium on macOS. Safari, Firefox, Windows ClearType and phone screenshots may differ; the averaged catalog is one point lower here and hedges that risk.
- **Synthetic queries.** No real screenshots, photographed text, colored backgrounds or letter-spacing beyond training augmentation are measured.
- **Gates.** Held-out families at 8–10 characters: 89.4% top-five, above the 80% target. Seen families: 91.7% at 8–10 characters, below the 95% target. Other scripts (70%) and Hanzi (56%) stay well below Latin instead of within five points; 99.1% of answers can draw the script, not all; the italic head is 97.6% (the matched face's posture is right 99.4%). The two letter-distance style targets are not met, and the metrics themselves are unreliable beyond the nearest twenty designs.
- **Filtering by the predicted posture was rejected**: restricting candidates to upright or italic faces lowered development top-five from 61.7% to 59.7%, because 3% of posture predictions are wrong.

## Reproduce

```sh
node scripts/python.mjs -m train.style_teacher                  # faces, letter-by-letter distances, twins
node scripts/python.mjs -m train.style_bench plan               # frozen benchmark
node scripts/python.mjs -m train.style_bench instances --workers 6
node scripts/style-bench-browser.mjs
node scripts/python.mjs -m train.style_bench pack
node scripts/python.mjs -m train.style_bench sketches
node scripts/python.mjs -m train.style_catalog                  # FreeType references
node scripts/python.mjs -m train.style_bench instances --references --workers 6
node scripts/style-references-browser.mjs                       # Chromium references
node scripts/python.mjs -m train.style train --run evaluation-large --architecture font-conv64-128-192-256-256-v4 --lr 3e-4 --warm .data/encoder/large-refine/best.pt --steps 30000 --seed 20260923
node scripts/python.mjs -m train.style compare --run evaluation-large
node scripts/python.mjs -m train.style train --run plain-10k --architecture font-conv64-128-192-256-256-v4 --lr 1.5e-4 --warm .data/style/evaluation-large/best.pt --steps 10000 --seed 20260923
node scripts/python.mjs -m train.style train --run pairs-10k --architecture font-conv64-128-192-256-256-v4 --lr 1.5e-4 --warm .data/style/evaluation-large/best.pt --steps 10000 --seed 20260923 --pairs 1   # rejected
node scripts/python.mjs -m train.style train --run wider-20k --architecture font-conv96-192-288-384-384-v5 --lr 2e-4 --warm .data/style/plain-10k/best.pt --steps 20000 --seed 20260924
node scripts/python.mjs -m train.style export --run wider-20k               # the exported encoder is what final, breakdown and the catalog measure
node scripts/python.mjs -m train.style catalog --run wider-20k --source browser
node scripts/python.mjs -m train.style final --run wider-20k,evaluation-large,evaluation-small --source browser
node scripts/python.mjs -m train.style breakdown --run wider-20k            # by length, style, case and script
node scripts/python.mjs -m train.style deploy --run wider-20k
node scripts/python.mjs -m scripts.preview_swap                             # catalog swap on collected previews
node scripts/python.mjs -m train.style_bench plan --name catalog            # catalog benchmark: every family, fresh text
node scripts/python.mjs -m train.style_bench instances --name catalog --workers 6
node scripts/python.mjs -m train.style_bench render --name catalog
node scripts/python.mjs -m train.style_bench pack --name catalog
node scripts/python.mjs -m train.style train --run wider-plain-10k --architecture font-conv96-192-288-384-384-v5 --lr 1.5e-4 --warm .data/style/wider-20k/best.pt --steps 10000 --seed 20260925
node scripts/python.mjs -m train.style train --run catalog-30k --architecture font-conv96-192-288-384-384-v5 --roles train,development,test --select catalog:validation --lr 1.5e-4 --warm .data/style/wider-plain-10k/best.pt --steps 30000
node scripts/python.mjs -m train.style export --run catalog-30k             # 6-bit weights
node scripts/python.mjs -m train.style catalog --run catalog-30k --source browser   # 4-bit vectors, references at three sizes
node scripts/python.mjs -m train.style final --run catalog-30k --source browser     # read on the catalog test: the run trained on every family
node scripts/python.mjs -m train.style breakdown --run catalog-30k
node scripts/python.mjs -m train.style deploy --run catalog-30k
node scripts/python.mjs -m train.style_photos                                # WhatFontIs photographs, tracked at every check
node scripts/style-bench-engines.mjs webkit && node scripts/python.mjs -m train.style_bench pack --name catalog-webkit   # also firefox, and chromium --size 12
node scripts/python.mjs -m train.style project --run catalog-30k --dimensions 64
node scripts/python.mjs -m train.style train --run catalog-30k-64r --architecture font-conv96-192-288-384-384-v5 --roles train,development,test --select catalog:validation --lr 5e-5 --warm .data/style/catalog-30k-64/best.pt --steps 5000 --check 1250
node scripts/python.mjs -m train.style train --run student-10k --architecture font-sep96-192-288-384-384-v7 --teacher catalog-30k-64r --warm none --roles train,development,test --select catalog:validation --lr 1e-3 --steps 10000 --photo 0.4
node scripts/python.mjs -m train.style train --run direct-10k --architecture font-sep96-192-288-384-384-v7 --warm none --dimensions 64 --seed 2290464039 --roles train,development,test --select catalog:validation --lr 1e-3 --steps 10000 --photo 0.4   # the control
node scripts/python.mjs -m train.style train --run student-30k --architecture font-sep96-192-288-384-384-v7 --teacher catalog-30k-64r --warm .data/style/student-10k/best.pt --roles train,development,test --select catalog:validation --lr 5e-4 --steps 20000 --photo 0.4
node scripts/python.mjs -m train.style train --run student-30k-q4 --architecture font-sep96-192-288-384-384-v7 --cluster 4 --teacher catalog-30k-64r --warm .data/style/student-30k/best.pt --roles train,development,test --select catalog:validation --lr 2e-4 --steps 3000 --check 1000 --photo 0.4
node scripts/python.mjs -m train.style final --run student-30k --source browser     # the release read: catalog test role, then breakdown and deploy
node scripts/python.mjs -m train.style breakdown --run student-30k
node scripts/python.mjs -m train.style deploy --run student-30k
node scripts/catalog-files.mjs                                              # every other catalog, with the shipped encoder
node checks/encoder.mjs models/encoder/encoder.json models/encoder/google-fonts.json bench/style-runtime.json
node scripts/demo-build.mjs
node scripts/python.mjs -m train.style_open plan                            # other catalogs: open families never trained on, read against every shipped catalog
node scripts/python.mjs -m train.style_bench render --name open && node scripts/python.mjs -m train.style_bench pack --name open
node scripts/python.mjs -m train.style_open evaluate --run student-30k
node scripts/python.mjs -m train.style_reads --run student-30k                # other rasterizers, 12 px, 4-bit and product-quantized rows
node scripts/python.mjs -m train.style_teacher build --workers 10             # the teacher over Google and every open face (bench/open-fonts.json)
node scripts/python.mjs -m train.style train --run open-30k --architecture font-sep96-192-288-384-384-v7 --teacher catalog-30k-64r --warm .data/style/student-30k/best.pt --roles train,development,test --select catalog:validation --lr 5e-4 --steps 30000 --check 2500 --photo 0.4
node scripts/python.mjs -m train.style export --run open-30k && node scripts/python.mjs -m train.style catalog --run open-30k --source browser
node scripts/python.mjs -m train.style final --run open-30k --source browser && node scripts/python.mjs -m train.style breakdown --run open-30k && node scripts/python.mjs -m train.style deploy --run open-30k
node scripts/python.mjs -m train.style_open plan --held-out                  # the open read on the tenth never trained on
node scripts/embeddings.mjs screens retina forum photos                     # every real picture (photos.md) read as the page reads it
node scripts/use-set.mjs                                                    # those pictures and the catalogs' rows, each marked whether it may train
node scripts/python.mjs -m train.style_use pack
node scripts/python.mjs -m train.style_use train --run use-3k --start pangram-30k --steps 3000 --hold 15
cp .data/style/use-3k/3000.pt .data/style/use-3k/best.pt                    # the step chosen; then export, catalog, final, breakdown, deploy as above
```

Preview catalogs are recompiled with `scripts.preview_catalog` after any encoder change; the compiler indexes faces whose captures are complete and reports the rest, so a live collection no longer stops the build.
