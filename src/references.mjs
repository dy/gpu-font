// Catalogs from fonts the browser can draw: the Latin lines of the shipped catalogs (train/style_catalog.py), drawn by
// canvas at 48 px with 12 px margins (scripts/style-references-browser.mjs) and prepared as any crop, so their vectors
// rank alongside the shipped ones.
import { prepareLine } from './line.mjs'
import { embedWindows, unit, pack, rowBytes, validDimensions } from './catalog.mjs'

export const LATIN = { lower: ['hamburgefonts', 'quickjivexy', 'dwarflpzm'], upper: ['HAMBURGEFONTS', 'QUICKJIVEXY', 'DWARFLPZM'] }
const ALPHABET = { lower: 'abcdefghijklmnopqrstuvwxyz', upper: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' }, SIZE = 48, PAD = 12
// Every reference line is drawn at each of these sizes and the face's vector averages them all: small text upscaled to
// the model's window looks unlike large text shrunk to it, and references at 48 px alone missed 16 px crops one time
// in four (bench/style.md, Reference sizes). The repository's renderer (scripts/style-references-browser.mjs) uses the same list.
export const SIZES = [16, 24, 48]

// A specimen's cover, two letters of both cases, as a row of its own: a two-glyph crop matches neither a lowercase nor an
// uppercase line of a dozen letters (bench/photos.md, Pangram Pangram's own pictures). train/style_catalog.py draws the same.
export const SHORT = ['Aa']

// The ten digits, a row of their own: a face's letters say little of its digits, and a crop of a price or a date holds
// nothing else (bench/style.md, Digits). train/style_catalog.py draws the same.
export const DIGITS = ['0123456789']

// Reference lines per case. A letter the face lacks falls back to another font, so its width changes with the fallback;
// a face missing letters uses its own letters of that case, as the shipped catalogs do, and a case with fewer than 8 is skipped.
// A face that has both cases also gets the cover line, and one that draws all ten digits the digits.
export function plan(ctx, family) {
  const width = (letter, fallback) => { ctx.font = `${SIZE}px "${family}", ${fallback}`; return ctx.measureText(letter).width }
  const out = {}, drawn = letters => [...letters].filter(l => width(l, 'monospace') === width(l, 'serif')).join('')
  for (const [kase, letters] of Object.entries(ALPHABET)) {
    const own = drawn(letters)
    if (own.length === letters.length) out[`Latn-${kase}`] = LATIN[kase]
    else if (own.length >= 8) out[`Latn-${kase}`] = own.match(/.{1,12}/g).slice(0, 3)
  }
  if (out['Latn-lower'] && out['Latn-upper']) out['Latn-mixed'] = SHORT
  if (drawn(DIGITS[0]) === DIGITS[0]) out.digits = DIGITS
  return out
}

// One reference line at `size`, black on white, as the reference renders store it: the red channel as gray. A `face`
// ({ weight, style }) draws that face of the family, as the same-text stage does; the references draw the family's default.
export function drawLine(ctx, family, text, size = SIZE, face = {}) {
  const canvas = ctx.canvas, font = `${face.style ?? 'normal'} ${face.weight ?? 400} ${size}px "${family}"`
  ctx.font = font
  const b = ctx.measureText(text)
  canvas.width = Math.max(1, Math.ceil(b.actualBoundingBoxLeft + b.actualBoundingBoxRight) + PAD * 2)
  canvas.height = Math.max(1, Math.ceil(b.actualBoundingBoxAscent + b.actualBoundingBoxDescent) + PAD * 2)
  ctx.fillStyle = 'white'; ctx.fillRect(0, 0, canvas.width, canvas.height); ctx.fillStyle = 'black'; ctx.font = font
  ctx.fillText(text, PAD + b.actualBoundingBoxLeft, PAD + b.actualBoundingBoxAscent)
  const image = ctx.getImageData(0, 0, canvas.width, canvas.height)
  for (let p = 0; p < image.data.length; p += 4) image.data[p + 1] = image.data[p + 2] = image.data[p]
  return image
}

// Rows as the repository's exporter packs them: L2-normalized, 4 bits a dimension with one scale per row, scales to 6
// significant digits. Four bits rank as well as eight (bench/style.md, Quantization) at half the size.
export function packVectors(rows) {
  const d = rows[0]?.length
  if (!validDimensions(d) || rows.some(r => r.length !== d)) throw new Error('Invalid embedding dimensions')
  const scales = rows.map(r => Math.max(Math.max(...r.map(Math.abs)) / 7, 1e-12)), values = new Int8Array(rows.length * d)
  rows.forEach((r, i) => r.forEach((v, k) => { values[i * d + k] = Math.max(-7, Math.min(7, Math.round(v / scales[i]))) }))
  return { encoding: 'int4-base64', shape: [rows.length, d], data: toBase64(pack(values, 4)), scales: scales.map(s => Number(s.toPrecision(6))) }
}
function toBase64(bytes) {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}

// Both catalogs' faces and rows in one; a face of the second replaces a face of the first with the same id. Rows are
// copied as packed, so both catalogs must pack them alike.
export function joinCatalogs(first, second) {
  const replaced = new Set(second.faces.map(f => f.id)), kept = first.faces.filter(f => !replaced.has(f.id)), faces = [...kept, ...second.faces]
  return { ...second, faces, vectors: stack([first, second], faces, (face, n) => n || !replaced.has(face.id)) }
}
// A packed catalog cut to the faces `keep` accepts, with their own rows, learned ones left out.
export function cutCatalog(catalog, keep) {
  const faces = catalog.faces.filter(keep), held = new Set(faces)
  return { ...catalog, faces, vectors: stack([catalog], faces, face => held.has(face)) }
}
// A catalog with one more line for faces it holds: the rows `lines` has for them follow its own, its faces and rows as they were.
export function addLines(catalog, lines) {
  const held = new Set(catalog.faces.map(f => f.id))
  return { ...catalog, vectors: stack([catalog, lines], catalog.faces, face => held.has(face.id)) }
}
// A catalog with rows learned from pictures of its fonts in use (scripts/learned.mjs), { face: id, vector }, after its own.
// `learned` counts them, so learning again replaces them; joining catalogs or adding lines leaves them out. A row's `scripts`,
// where its font was met in them, join those its face declares: a catalog made from Latin lines says nothing of the kana.
export function withLearned(catalog, rows) {
  const bare = { ...catalog, vectors: stack([catalog], catalog.faces, () => true) }
  if (!rows.length) return bare
  const at = new Map(catalog.faces.map((f, i) => [f.id, i])), owners = rows.map(r => at.get(r.face))
  if (owners.includes(undefined)) throw new Error(`Rows learned for a face the catalog does not hold: ${rows[owners.indexOf(undefined)].face}`)
  const vectors = stack([bare, { ...catalog, vectors: { ...packVectors(rows.map(r => r.vector)), owners } }], catalog.faces, () => true)
  const met = Map.groupBy(rows.filter(r => r.scripts), r => r.face)
  const faces = catalog.faces.map(f => met.has(f.id) && f.scripts ? { ...f, scripts: [...new Set([...f.scripts, ...met.get(f.id).flatMap(r => r.scripts)])].sort() } : f)
  return { ...bare, faces, vectors: { ...vectors, learned: rows.length } }
}
// The rows of the catalogs' faces that `keep` accepts, as packed, each owned by the face of `faces` with its id; learned rows stay out.
function stack(catalogs, faces, keep) {
  const [{ vectors: { learned: _, ...vectors }, dimensions }] = catalogs, size = rowBytes(vectors, dimensions), at = new Map(faces.map((f, i) => [f.id, i])), rows = [], scales = [], owners = []
  if (catalogs.some(c => c.vectors.encoding !== vectors.encoding || c.dimensions !== dimensions)) throw new Error('Catalogs pack their vectors differently')
  for (const [n, catalog] of catalogs.entries()) {
    const bytes = Uint8Array.from(atob(catalog.vectors.data), c => c.charCodeAt(0))
    const own = catalog.vectors.owners.length - (catalog.vectors.learned ?? 0)
    catalog.vectors.owners.forEach((owner, r) => {
      if (r >= own || !keep(catalog.faces[owner], n)) return
      rows.push(bytes.subarray(r * size, (r + 1) * size)); scales.push(catalog.vectors.scales[r]); owners.push(at.get(catalog.faces[owner].id))
    })
  }
  const packed = new Uint8Array(rows.length * size)
  rows.forEach((row, i) => packed.set(row, i * size))
  return { ...vectors, shape: [rows.length, dimensions], data: toBase64(packed), scales, owners }
}

// A version 3 catalog of `faces`: { id, family, styleName, weight, style, source, ... }, where `source` is what a FontFace
// loads (font bytes, `url(...)`, or `local("PostScript name")` for an installed face). Other fields become the catalog
// face; `familyId` defaults to `local:<family>` and `scripts` to Latin. `project` returns one projection per window;
// `preparation` and `binding` come from the encoder; `source` names the catalog. Faces with no Latin letters, or that fail to load, are returned as skipped.
// `kinds` draws only those lines of the plan, for a catalog that holds the others (addLines).
export async function buildCatalog(faces, { project, preparation, binding, source = 'my-fonts', kinds, progress = () => {}, signal }) {
  const ctx = document.createElement('canvas').getContext('2d'), entries = [], rows = [], owners = [], skipped = [], seen = new Set()
  // One vector per case: each line at each size, its windows embedded as a crop's are, all averaged.
  const embedCase = lines => Promise.all(lines.map(windows => project(windows).then(embedWindows))).then(embedded => unit(embedded.reduce((sum, e) => sum.map((v, d) => v + e[d]), new Float32Array(embedded[0].length))))
  const finish = async (face, cases) => {
    const vectors = await Promise.all(cases), owner = entries.length
    if (!vectors.length) { skipped.push(face); return }
    for (const vector of vectors) { rows.push(vector); owners.push(owner) }
    const { source, ...meta } = face
    entries.push({ familyId: `local:${face.family}`, scripts: ['Latn'], ...meta })
  }
  // A face is drawn and prepared while the model still runs the one before it; faces finish in order.
  let previous = Promise.resolve()
  for (const [done, face] of faces.entries()) {
    if (signal?.aborted) break
    progress(done, faces.length)
    if (seen.has(face.id)) continue
    seen.add(face.id)
    const font = new FontFace('gpu-font-reference', face.source)
    try { await font.load() } catch { skipped.push(face); continue }
    document.fonts.add(font)
    let cases
    try {
      const lines = Object.entries(plan(ctx, font.family)), lettered = lines.some(([kind]) => kind !== 'digits')
      cases = lines.filter(([kind]) => kinds ? kinds.includes(kind) : lettered)  // digits alone index no new face
        .map(([, lines]) => SIZES.flatMap(size => lines.map(text => prepareLine(drawLine(ctx, font.family, text, size), { ...preparation, deskew: true, sampler: 'windows' }))).filter(p => p.status === 'ok').map(p => p.windows))
        .filter(lines => lines.length).map(embedCase)
    } finally { document.fonts.delete(font) }
    const current = previous.then(() => finish(face, cases))
    await previous; previous = current
  }
  await previous
  progress(faces.length, faces.length)
  const catalog = entries.length ? { version: 3, kind: 'font-catalog', ...binding, dimensions: rows[0].length, source, referenceMethod: `faces-cases-cover-digits-browser-${SIZES.join('-')}`,
    faces: entries, vectors: { ...packVectors(rows.map(r => Array.from(r))), owners } } : null
  return { catalog, skipped }
}
