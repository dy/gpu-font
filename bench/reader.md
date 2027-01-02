# The line reader and the crop's own words

A crop's embedding is compared with catalog rows made from fixed reference lines. Set the shortlist's faces in the crop's own text instead and the comparison is letter for letter. [photos.md](photos.md) measured what that is worth with the text known: eighteen points of first place. This report is about getting the text without asking for it: a line reader small enough to ship beside the encoder, and what the two together do on the final photographs.

## What it is

`models/reader/reader.json` reads one line of Latin text: space, digits and the 52 letters; an accented letter reads as its base letter. It takes the strip `prepareLine`'s `line` sampler gives (`src/line.mjs`): the whole line, deskewed as a crop is, 48 pixels tall and as wide as the line is, up to 1,024. Architecture `read-24-48-96-160-v1` (`train/read.py`):

| Stage | Layers | Output |
|---|---|---|
| Three stride-2 blocks | a dense 3×3 to 24 channels, then depthwise 3×3 + pointwise to 48 and to 96 | 96 × 6 rows × W/8 columns |
| Fold | the six rows become channels | 576 × 1 × W/8 |
| Mix and context | pointwise to 160, then three 1×3 depthwise taps along the line at dilations 1, 2 and 4, each with a pointwise | 160 × 1 × W/8 |
| Head | pointwise to 64 classes (blank + 63) | one logit per class per column |

Connectionist temporal classification over the columns, eight pixels each; greedy decoding collapses repeats and drops blanks. 187,264 weights, rounded per output row to 6 bits as the encoder's are: 222 KB on disk, 156 KB gzipped. The browser runs it on the CPU (`src/reader.mjs`), 73 ms a line at the median; a strip of 600 pixels is about twenty million multiply-adds.

## How it was trained

On the style stream's own views, nothing collected for it: words of 1–24 characters drawn by `train.style_data` in the 23,111 Latin faces of the training families, 15% clean, the rest damaged as the encoder's views are, half of those on photographed surfaces (`--photo 0.5`). Labels come free with the render. 20,000 steps of 48 strips, AdamW with a one-cycle schedule peaking at 2e-3, weight decay 1e-4, six data workers: 26 minutes on an M4 Max, the process tree peaking at 9.4 GB.

Faces of the held-out open families and the test Google families never trained it. 768 views of those 3,128 faces, half clean and half damaged, are its development set:

| Views of unseen fonts | Character error | Whole line right |
|---|---:|---:|
| Clean renders | 11.9% | 70.3% |
| Damaged, half on surfaces | 29.3% | 46.7% |

The error fell steadily to 15,000 steps and flattened after. A larger reader would read better; this one is sized for the download.

**Digits.** Its letter pools held no digit, so that reader had never seen one and read no line of digits right. `reader-digits` continues it for 12,000 steps at half the learning rate with each family's own ten digits among its letters, and one line in six digits alone, as a price or a date is. On views of unseen fonts, drawn afresh, half clean and half damaged:

| Views | Before: character error | Whole line right | After: character error | Whole line right |
|---|---:|---:|---:|---:|
| Letters, clean | 11.8% | 68.8% | 12.1% | 68.8% |
| Letters, damaged | 32.1% | 43.8% | 32.7% | 43.2% |
| Digits, clean | 100.2% | 0.0% | 10.2% | 84.5% |
| Digits, damaged | 100.1% | 0.0% | 15.5% | 65.8% |

## On the photographs

400 of the final WhatFontIs-Bench photographs (bench/sametext.json): Google families the encoder never trained on, 42 of them, drawn by seed 1 from the 840 with a text label, each at the set's crop box. The same crop and embedding ranked three ways over every shipped catalog, 105,604 families, with twin credit as every read gives it:

| Ranking by | First | Top five | Top twenty | By family, first | By family, top five |
|---|---:|---:|---:|---:|---:|
| The catalog's rows and use | 27.3% | 57.3% | 76.5% | 26.8% | 55.9% |
| The same, with the first 30 set in the label's text | 52.3% | 74.8% | 79.5% | 51.7% | 73.8% |
| The same, with the first 30 set in the text the reader read | 50.8% | 74.5% | 79.5% | 50.1% | 73.5% |

The reader read these crops with a character error of 11.2%, the whole word right 68.5% of the time. What its text buys is what the true text buys, to two points in first place and none in the top five: a misread letter or two still sets the faces in nearly the right word, and the catalog score is still counted. 0.4.3 read the same 400 at 31.0% first and 56.0% top five by its rows, 45.8% and 71.8% with the reader's text; use in the ranking, and a second stage fair to the faces it cannot draw, made the difference. Later releases gave some of it back, 56.0% and 76.5%, then 55.3% and 74.5%, now 50.8% and 74.5%: the catalogs grew by rows learned from use and by several weights of Adobe's families, and the model itself has trained on which fonts people use ([style.md](style.md#fourteenth-step-training-on-use)). These 42 are asked for as often as any other here, and seldom are in use. Websites, where fonts come as often as people use them, gained four points in first place by the same step ([Popular fonts](photos.md#popular-fonts)). The crop is read as the page reads it, as it stands and cleaned ([photos.md](photos.md#reading-a-crop)), and the cleaned reading is the one set beside the faces.

The same-text stage (`src/sametext.mjs`) draws the first 30 rows' faces in the text at the three reference sizes where the page can load the font, prepares and embeds each as it does a crop, averages the sizes, and moves the face's score half way from its likeness to the catalog toward the cosine with the crop's embedding; what use added stays. Drawn words score higher than reference lines do, for right and wrong faces alike, so a face that cannot be drawn moves as far as the drawn ones do on average: 0.4.3 left it where it was, and every undrawable font lost its own crops to the look-alikes Google Fonts serves. Here only Google Fonts drew (the measurement loads faces from Google Fonts by name); on the page every face with a loadable file draws, and every one installed on the visitor's machine. In Chromium on Apple Metal, on a machine shared with other work, both same-text rankings together took 361 ms a photograph at the median, the read 114 ms and the catalog match with its two readings 332 ms, on an evening when other work held most of it; 218, 53 and 172 ms on a calmer one. The page holds its list for this stage a second at most: past that, with a slow connection or a busy GPU, it shows the catalog's order, and sorts it again when the words are drawn.

## Websites

Text on a page is not a photograph: a line of fourteen pixels, where a photograph's stands two hundred tall. 400 lines from held-out websites, the first of [Popular fonts](photos.md#popular-fonts) whose font a catalog holds, fonts as often as websites use them, in Popular ([report](sametext-websites.json)):

| Ranking by | First | Top five | Top twenty |
|---|---:|---:|---:|
| The catalog's rows and use | 65.5% | 88.8% | 93.8% |
| With the first 30 set in the text the reader read | 68.5% | 87.3% | 93.5% |
| The same, the fonts macOS installs drawn too | 67.3% | 87.3% | 93.5% |
| With the first 30 set in the true text | 68.0% | 86.5% | 93.8% |

The stage as 0.4.3 had it, set on the new ranking, lowered the websites' first place, 42.0% without it and 37.0% with it on 400 other lines over an earlier cut of these catalogs, for two reasons. A font the page could not draw kept its catalog score while the drawn ones gained, so Times New Roman and Futura lost to look-alikes; now it gains what they gain. And the drawn words weighed half whatever the crop: a line shorter than the encoder's 48 pixels is enlarged to them and its letters are no longer the drawn ones, so now the words weigh half times the share of 48 pixels the line has. On the 400 lines where the weight was chosen, half regardless gave 52.2% first and 76.2% in the top five, by the line's height 58.2% and 78.2%; the photographs, all taller, keep half, which they need: 54.5% first on 440 of them against 50.5% at three tenths. Setting the words at the crop's own size instead of the reference sizes was tried on the same lines and gained nothing.

## On the page

After a match the page reads the crop's line, shows the words read in every preview so each candidate can be seen in the picture's own text, and with WebGPU sorts the shortlist by both scores and use; the note under the matches says which text was used. Editing any preview re-ranks with the typed text, so a misread costs one correction. Without WebGPU the words still show, and the catalog's order stands: the thirty faces at three sizes would take the CPU half a minute.

## Limits

- Latin letters, digits and space. Punctuation is not read, because the stream draws none; Cyrillic and Greek wait for the same recipe.
- Case is where it errs most on display faces: capitals read as lowercase shapes when a face draws them alike.
- A crop that holds a whole scene rather than a line reads poorly; the measurement above is at the set's crop boxes, as the page's crop tool gives them.
- A line wider than about twenty times its height is squeezed to 1,024 pixels rather than cut.

## Reproduce

```sh
node scripts/python.mjs -m train.read train --run reader-20k --steps 20000 --check 1000 --workers 6 --photo 0.5
node scripts/python.mjs -m train.read train --run reader-digits --warm reader-20k --steps 12000 --lr 1e-3 --workers 4 --photo 0.5
node scripts/python.mjs -m train.read export --run reader-digits --bits 6  # .data/read/reader-digits/reader.json → models/reader/reader.json
node scripts/sametext.mjs --sample 400 --seed 1                           # with `npm run demo` running; writes bench/sametext.json
node scripts/sametext.mjs --websites                                      # the same stage on held-out websites; bench/sametext-websites.json
```
