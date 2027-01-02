# gpu-font

Find the font in an image, in your browser. Crop a line of text from a screenshot or a design and get the closest font families, with weight and style, from Google Fonts and other free catalogs.

[![Video: a crop of "NIGHT MARKET" matched to Oswald Medium, then Akshar Medium and Hubot Sans SemiBold](https://img.youtube.com/vi/vw1CAHE7Q8I/maxresdefault.jpg)](https://youtu.be/vw1CAHE7Q8I)

**[Try it](https://dy.github.io/gpu-font/)** · [Watch the video](https://youtu.be/vw1CAHE7Q8I)

- Runs on the user's device, on WebGPU or the CPU: no server, no API key, the image is never uploaded.
- Names the face, not only the family: Bold Italic, Light and so on.
- Searches the 8,400 families people meet most, Google Fonts, the classics and what designers show now among them, or 105,604 in all, from Google Fonts, DaFont, Adobe Fonts, macOS, GitHub font repositories, Debian, Font Library, Latinotype, WhatFontIs, Pangram Pangram and others.
- Where a crop leaves doubt, a font in wide use comes before its rare look-alikes; a clear crop of a rare font still names it.
- Kinds of one family with identical letters fold into one row, in every catalog: IBM Plex Sans KR and IBM Plex Sans Arabic show under IBM Plex Sans, Khmer OS Fasthand with Khmer OS Freehand. A different font that borrows the letters, like Parastoo with Lora's Latin, keeps its own row.
- Finds a family by name anywhere in the ranking, at its rank for the crop.

It is experimental: on lines of text from websites it never learned from, the right font is among the first five 82% of the time and first 62%; of the 84 fonts used most, which set three such lines in four, 94% and 72%.

## Usage

```sh
npm install gpu-font
```

```js
import { createMatcher } from 'gpu-font'

const matcher = await createMatcher()   // Google Fonts

// imageData: a crop of text, such as canvas.getContext('2d').getImageData(x, y, width, height)
const [best] = await matcher.match(imageData)

best.face.family      // 'Playfair Display'
best.face.styleName   // 'Regular'
best.score            // 0.87
```

`match` returns families best first, or `[]` when the image holds no text. Of a button or a banner only the surface its text stands on is read, not the page round it; a crop of several lines is read line by line; a line that is not already two-tone is read as it stands and cleaned (its ink found by colour and drawn black on white), and a line set steeply on a slant is read turned level as well; each family keeps its best reading. Each match has:

- `face`: the closest face: `family`, `styleName`, `weight` (100–900), `style` (`normal` or `italic`), and `sourceUrl` outside Google Fonts. A family Google Fonts no longer lists stays, with `delisted: true` and a `sourceUrl` to its files.
- `score`: similarity from -1 to 1, higher is closer.
- `likely`: the order of the matches: how many of the family's reference vectors lie near the crop and how near, and the family's use, which weighs the more the less certain the crop ([measured](https://github.com/dy/gpu-font/blob/main/bench/style.md#use)).
- `siblings`: names of same-named families with the same letters, folded into this one.

`matcher.threshold` is a score below which the crop's font is probably in no catalog, when the model ships one; it is `null` now. Whether a photographed font is in the catalog turned out not to be readable from its match ([measured](https://github.com/dy/gpu-font/blob/main/bench/photos.md#rejection)): the closest design comes back either way, and a low score means a far design, not an absent one.

`matcher.destroy()` releases the GPU.

The crop's own words rank better than any reference line. `createReader()` loads a 156 KB line reader; `rerank` sets the first 30 matches in a text, drawn by a function you supply for the faces you can load, and moves each one's score toward its match in that text ([measured](https://github.com/dy/gpu-font/blob/main/bench/reader.md): first place 38% → 56% on photographs, 52% → 56% on websites):

```js
import { createMatcher, createReader, rerank } from 'gpu-font'

const matcher = await createMatcher(), reader = await createReader()
const matches = await matcher.match(imageData)
const text = reader.read(imageData)?.text ?? ''   // 'HUGGING'; or let the person type it
const ranked = await rerank(matches, text, { embedding: await matcher.embed(imageData), encoder: matcher.encoder, draw, height: imageData.height })
// draw(match, text, size) → ImageData of the match's face drawing `text` at `size` px, or null when you cannot load that face
// height: the line's, in pixels; under 48 the drawn words count for less, since the crop's small letters were enlarged
```

Without a bundler, import it from a CDN:

```html
<script type="module">
  import { createMatcher } from 'https://cdn.jsdelivr.net/npm/gpu-font@0.4/src/match.mjs'
</script>
```

In Node, pass raw RGBA pixels, for example from [sharp](https://sharp.pixelplumbing.com):

```js
import sharp from 'sharp'

const { data, info } = await sharp('crop.png').ensureAlpha().raw().toBuffer({ resolveWithObject: true })
const matches = await matcher.match({ data, width: info.width, height: info.height })
```

## Catalogs

A matcher searches one catalog. A catalog holds font names, links and style vectors, not font files: get the fonts from their source.

```js
import { createMatcher, catalogs } from 'gpu-font'

const matcher = await createMatcher(catalogs.debian)
```

`createMatcher(popular)` searches what the page opens with: Google Fonts and every family of the other catalogs in wide use (`import { popular } from 'gpu-font'`, in the repository now, on npm with the next release).

| `catalogs.` | Families | |
|---|---:|---|
| `google-fonts` (default) | 2,014 | [Google Fonts](https://fonts.google.com) |
| `debian` | 2,099 | [Debian's font packages](https://packages.debian.org/sid/fonts/) |
| `fontlibrary` | 1,206 | [Font Library](https://fontlibrary.org/) |
| `dafont` | 96,212 | [DaFont](https://www.dafont.com/), from its preview images: one face a family, weight and style unknown |
| `adobe-fonts` | 4,727 | [Adobe Fonts](https://fonts.adobe.com/), from its specimen pages: one face a family, several weights of the best known |
| `github` | 3,444 | Openly licensed font repositories on GitHub, from their files |
| `latinotype` | 277 | [Latinotype](https://www.latinotype.com/), from its typeface pages: every style shown there, named as the foundry names it |
| `whatfontis` | 226 | [WhatFontIs](https://www.whatfontis.com/), from its own renders: the fonts of its benchmark no other catalog holds, one face a family |
| `pangram-pangram` | 202 | [Pangram Pangram](https://pangrampangram.com/), from its font files, by the foundry's permission: every cut and its variable twin, weight and style known; the page draws each face from the web fonts the foundry's site serves, for its preview and the second stage |
| `apple-system` | 126 | The typefaces macOS installs, Helvetica, Times, Futura and San Francisco among them, from their files; the page draws them where they are installed |
| `in-use` | 2,527 | Fonts no other catalog holds, learned from pictures of their use: text on two websites or more, answered requests on the DaFont forum, specimens in Wikipedia's articles on typefaces. A name, its weights where known, and style vectors |
| `other` | 1,321 | Sources under 100 families: Uncut, Use & Modify, Velvetyne, Fontshare, Fontsource, Bye Bye Binary, Collletttivo, Tunera, Latin Modern, TeX Gyre, Paper Mono and more, and twenty-six foundries from their own pages: Klim, Grilli Type, DJR, CoType, Fontwerk, The Designers Foundry, Arillatype, Newglyph, Good Type, Sociotype, Order, Okay Type, Swiss Typefaces, Production Type, Displaay, CAST, Design Signal, TypeMates, MuirMcNeil, The Foundry Types, Signal, Studio Type, Naipe, Gallery Type, Local Type and Mira Mayne |

DaFont, Adobe Fonts and WhatFontIs are indexed from the images their sites show, not from font files, and ship as names, links and style vectors, the first two by the maintainer's decision, to which Adobe has since said by email it has no issues; Latinotype and the twenty-six foundries in Other ship the same way, by the maintainer's decision, from pictures of the words their pages set, or the pictures they show; Pangram Pangram ships the same way from its files, under the permission it gave to train on its library. Their terms are recorded in [bench/foundries.json](https://github.com/dy/gpu-font/blob/main/bench/foundries.json), and any of these catalogs comes down at its source's request.

A catalog built for this model also works from its URL: `createMatcher('https://example.com/my-catalog.json')`. To build one from your own font files, index them on the [Catalogs](https://dy.github.io/gpu-font/catalogs.html#my-fonts) page and press Download JSON.

A catalog fits only the model that built it: `createMatcher` refuses one whose `encoderSha256` differs. Each new model comes in a new minor version (0.5, 0.6…) with the shipped catalogs rebuilt, and the page always runs the latest. npm's default range, `^0.4.0`, stays within 0.4, so your catalog keeps working until you upgrade; then build it again.

## Offline

Everything the matcher needs ships in the package: the model, the catalogs and the modules, read from the package's own files, so `createMatcher()` works with no network once installed, in Node or bundled. The page needs the network only for previews, which it draws with fonts from Google Fonts or shows as small pictures, stored with the site or, for DaFont, loaded from DaFont; matching itself runs in the browser and sends nothing.

## Share and embed

The page's address holds what is on show. A font sample is its font, `?sample=`, and its text, `?text=`; any other source is `?style=`, the crop's style, the numbers the model reads from it, never its pixels; `?catalog=` is the catalog searched. Copy the address, or press Link under the matches, to share them. A link made with another model says so over the page's own sample.

`?catalog=` takes `popular`, which the page opens with, `all`, `google-fonts`, `dafont`, `adobe-fonts`, `github`, `debian`, `fontlibrary`, `latinotype`, `whatfontis`, `pangram-pangram`, `in-use`, `apple-system`, `other`, `my-fonts`, or one source inside Other, such as `collletttivo` or `typemates`. With `embed`, the page shows the matcher alone, searching only that catalog, to put on your own site:

```html
<iframe src="https://dy.github.io/gpu-font/?catalog=collletttivo&embed" allow="clipboard-write" style="width: 100%; height: 960px; border: 0"></iframe>
```

## How good it is

Every picture here shows a font whose name is known, on sites, threads, photographs and text the model never trained on and the ranking never counted, ranked as the page ranks:

| | First | Top five |
|---|---:|---:|
| [Text on websites](https://github.com/dy/gpu-font/blob/main/bench/photos.md#popular-fonts), each font as often as websites use it, 1,200 lines | 62% | 82% |
| The same, the 84 fonts used most, 923 lines | 72% | 94% |
| The same as a Retina screen shows it, every font, 324 lines | 65% | 84% |
| [One word on a real surface](https://github.com/dy/gpu-font/blob/main/bench/reader.md#on-the-photographs), photographed, in a Google font, 400 photographs | 51% | 75% |
| [Requests on the DaFont forum](https://github.com/dy/gpu-font/blob/main/bench/photos.md#results), cropped by hand, 151 | 50% | 68% |
| [Requests on the DaFont forum](https://github.com/dy/gpu-font/blob/main/bench/photos.md#forum-threads), cropped by a machine, 7,015 | 25% | 40% |
| [Rendered crops](https://github.com/dy/gpu-font/blob/main/bench/style.md#by-requirement) of 5–10 characters, every Google Fonts family equally often, 20,851 | 65% | 90% |

- **Websites** counts a font no catalog holds as missed: 6% of those lines. Arial, Helvetica and their kin are taken for one another at text sizes, so the right one is among the five more often than first. The page's second stage, which sets the first thirty fonts in the crop's own words, adds four points of first place where a catalog holds the font ([reader.md](https://github.com/dy/gpu-font/blob/main/bench/reader.md#websites)).
- **Photographs** include that stage. Over all 8,935 photographs of 447 fonts, most known to their catalog by a picture or two, the first stage alone finds 52% in the top five and 27% first; WhatFontIs, which built the set from its own catalog of over 1.2 million fonts, finds 93% and 84% of the whole set.
- **Requests** are scored where a catalog holds the answer: 74% of the first set, 87% of the second. On the same ones of the first Gemini 2.5 Flash finds 6% and GPT-4o-mini 19% in the top five, gpu-font 66% and 68%.
- **Rendered crops** ask for a rare font as often as for Roboto, and putting the fonts people use first costs there: by likeness alone the same model finds 73% first and 93% in the top five. Latin reads 91%, other scripts 84%, Chinese 60%; 16 px 84%, 24 px and up 92%. The matched face's weight is off by 9 of 900 on average, its slant right 99.6% of the time.

Not yet: hand-drawn letters, icons, symbols and emoji, a font told by its punctuation alone (29% top five; by its digits alone, 84%), and matching capitals when a catalog holds only lowercase (60% top five).

## Speed and size

- `createMatcher()` downloads about 2.0 MB, compressed: the model (6-bit weights, 0.34 MB) and the Google Fonts catalog (4-bit vectors, 1.7 MB). The page opens with Popular, 2.5 MB more. DaFont's catalog is 6.2 MB, GitHub 1.7 MB, Adobe Fonts 1.1 MB, Other 0.66 MB, Debian 0.60 MB, Font Library 0.57 MB, Pangram Pangram 0.53 MB, Seen in use 0.38 MB, Latinotype 0.23 MB, macOS 0.17 MB and WhatFontIs 0.03 MB; the page's All downloads them all, about 14 MB.
- With WebGPU, a match takes 0.02 to 0.06 s by the machine's load. Reading a photograph's lines as they stand and cleaned adds about 0.2 s; a screenshot, two-tone, about 0.05. Without it, it runs on the CPU: about 1.1 s in Chromium and 1.1–1.7 s in Node. All measured on an Apple M4 Max.
- The line reader is 0.16 MB compressed and reads a line in about 0.07 s on the CPU; setting the first 30 matches in its text takes about 0.24 s on WebGPU once their fonts are loaded. Without WebGPU the page shows the words read but keeps the catalog's order: on the CPU the thirty faces at three sizes would take half a minute.

## Development

Running the demo, training the model and building catalogs: [development.md](https://github.com/dy/gpu-font/blob/main/development.md).

## Inspired by

[gpu-lexer](https://gpu-lexer.vercel.app/), [gpu-time](https://github.com/arikchakma/gpu-time), [gpu-query](https://github.com/safzanpirani/gpu-query).

## License

[MIT](https://github.com/dy/gpu-font/blob/main/LICENSE). This work is also offered in the spirit described by the [Krishnized license](https://github.com/krishnized/license), which does not alter the MIT terms.
