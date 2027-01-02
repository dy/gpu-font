// Catalog vectors are tied to exact encoder bytes and a canonical preparation hash.
export const sha256 = async bytes => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2, '0')).join('')
const canonical = value => Array.isArray(value) ? value.map(canonical) : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])])) : value
export const preparationHash = preparation => sha256(new TextEncoder().encode(JSON.stringify(canonical(preparation))))
// Padded standard base64; one character class scans megabytes linearly where grouped quantifiers crawl.
export const base64 = text => text.length % 4 === 0 && /^[A-Za-z0-9+/]*={0,2}$/.test(text)

// Signed integers `bits` apiece (2 to 8) in a little-endian bit stream: value i fills bits i * bits onward. At 8 bits
// these are plain int8 bytes. Both directions stay in plain loops: they run over millions of weights.
export function pack(values, bits) {
  const bytes = new Uint8Array(Math.ceil(values.length * bits / 8)), mask = (1 << bits) - 1
  for (let i = 0, bit = 0; i < values.length; i++, bit += bits) {
    const word = (values[i] & mask) << (bit & 7)
    bytes[bit >> 3] |= word
    if (word > 255) bytes[(bit >> 3) + 1] |= word >> 8
  }
  return bytes
}
export function unpack(bytes, bits, count) {
  const values = new Int8Array(count), mask = (1 << bits) - 1, sign = 1 << (bits - 1)
  for (let i = 0, bit = 0; i < count; i++, bit += bits) {
    const value = ((bytes[bit >> 3] | bytes[(bit >> 3) + 1] << 8) >> (bit & 7)) & mask
    values[i] = value >= sign ? value - (1 << bits) : value
  }
  return values
}
// Catalog vectors: `dimensions` numbers a row (the encoder's output, 128 or 64), one scale per row, 8, 6 or 4 bits a number.
const VECTOR_BITS = { 'int8-base64': 8, 'int6-base64': 6, 'int4-base64': 4 }
// An embedding has a multiple of 16 numbers, 16 to 1024: what a style link or a catalog row can be read as.
export const validDimensions = d => Number.isInteger(d) && d >= 16 && d <= 1024 && d % 16 === 0
export function rowBytes(vectors, dimensions) {
  if (!VECTOR_BITS[vectors?.encoding]) throw new Error('Unknown vector encoding')
  if (!validDimensions(dimensions)) throw new Error('Invalid embedding dimensions')
  return dimensions * VECTOR_BITS[vectors.encoding] / 8
}

export function unit(values) {
  if (!values?.length || !Array.from(values).every(Number.isFinite)) throw new Error('Invalid embedding')
  const norm = Math.hypot(...values)
  if (norm <= 1e-12) throw new Error('Zero embedding')
  return Float32Array.from(values, v => v / norm)
}

export function embedWindows(projections) {
  if (!Array.isArray(projections) || !projections.length || projections.length > 3) throw new Error('Expected one to three projections')
  if (!validDimensions(projections[0]?.length)) throw new Error('Invalid embedding dimensions')
  const sum = new Float32Array(projections[0].length)
  for (const p of projections) {
    if (p?.length !== sum.length) throw new Error('Invalid embedding dimensions')
    const vector = unit(p)
    for (let i = 0; i < sum.length; i++) sum[i] += vector[i]
  }
  return unit(sum)
}

// A row learned from a font's use (src/references.mjs withLearned, the last `learned` rows of a catalog) counts a fiftieth less
// than one drawn from its letters: at par, such rows drew clean text to widely used fonts (bench/style.md, Votes).
const LEARNED = .02
// A family of forty cuts has hundreds of rows, and by their number alone outvoted the font a crop shows: past a few, a family's
// drawn rows count together as the root of how many they are (bench/style.md, Votes).
const FEW = 4
export function weigh(faces, owners, learned = 0) {
  const drawn = owners.length - learned, counts = new Map()
  for (let r = 0; r < drawn; r++) { const family = faces[owners[r]].familyId; counts.set(family, (counts.get(family) ?? 0) + 1) }
  return Float32Array.from(owners, (owner, r) => r < drawn ? Math.sqrt(FEW / Math.max(FEW, counts.get(faces[owner].familyId))) : 1)
}
export function readCatalog(data, binding) {
  if (!data || ![1, 2, 3].includes(data.version) || data.kind !== 'font-catalog' || !validDimensions(data.dimensions) || (data.version === 3 ? data.referencesPerFace !== undefined : ![1, 4].includes(data.referencesPerFace))) throw new Error('Invalid font catalog')
  if (!binding?.encoderSha256 || !binding?.preparationSha256 || data.encoderSha256 !== binding.encoderSha256 || data.preparationSha256 !== binding.preparationSha256) throw new Error('Catalog was built with a different model: rebuild it with this one')
  const faces = data.faces, v = data.vectors, dimensions = data.dimensions
  if (!Array.isArray(faces) || !faces.length || faces.length > 100000 || faces.some(f => !f || ['id', 'familyId', 'family'].some(k => typeof f[k] !== 'string' || !f[k]) || !(f.level === undefined || (Number.isInteger(f.level) && f.level > 0 && f.level < 15))) || new Set(faces.map(f => f.id)).size !== faces.length) throw new Error('Expected unique catalog faces')
  const names = new Map()
  for (const f of faces) {
    if (names.has(f.familyId) && (data.version === 1 || names.get(f.familyId) !== f.family)) throw new Error('Conflicting catalog families')
    names.set(f.familyId, f.family)
  }
  const rows = data.version === 3 ? v?.shape?.[0] : faces.length * data.referencesPerFace
  if (!Number.isInteger(rows) || rows < faces.length || rows > 640000) throw new Error('Invalid reference count')
  if (!VECTOR_BITS[v?.encoding] || JSON.stringify(v.shape) !== JSON.stringify([rows, dimensions])) throw new Error('Invalid vector shape')
  const size = rows * rowBytes(v, dimensions)
  if (typeof v.data !== 'string' || v.data.length > Math.ceil(size / 3) * 4 || !base64(v.data)) throw new Error('Invalid vector bytes')
  const binary = atob(v.data), bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  if (bytes.length !== size) throw new Error('Truncated or trailing vectors')
  if (!Array.isArray(v.scales) || v.scales.length !== rows || v.scales.some(s => !Number.isFinite(s) || s <= 0)) throw new Error('Invalid vector scales')
  if (!Array.isArray(v.owners) || v.owners.length !== rows || v.owners.some(i => !Number.isInteger(i) || i < 0 || i >= faces.length)) throw new Error('Invalid vector owners')
  const counts = new Uint32Array(faces.length)
  v.owners.forEach(i => counts[i]++)
  if (counts.some(n => data.version === 3 ? n < 1 : n !== data.referencesPerFace)) throw new Error('Missing catalog owner')
  if (v.learned !== undefined && !(Number.isInteger(v.learned) && v.learned >= 0 && v.learned <= rows)) throw new Error('Invalid learned rows')
  // Dequantize and L2-normalize each row in place; plain loops keep per-face catalogs (tens of thousands of rows) fast.
  const packed = unpack(bytes, VECTOR_BITS[v.encoding], rows * dimensions), vectors = new Float32Array(rows * dimensions)
  for (let r = 0, o = 0; r < rows; r++, o += dimensions) {
    let norm = 0
    for (let d = 0; d < dimensions; d++) { const value = Math.fround(packed[o + d] * v.scales[r]); vectors[o + d] = value; norm += value * value }
    if (!Number.isFinite(norm)) throw new Error('Invalid embedding')  // float32 overflow, as stored
    if (!(norm > 1e-24)) throw new Error('Zero embedding')
    norm = Math.sqrt(norm) / (r < rows - (v.learned ?? 0) ? 1 : 1 - LEARNED)
    for (let d = 0; d < dimensions; d++) vectors[o + d] /= norm
  }
  return { faces: faces.map(f => ({ ...f })), vectors, owners: [...v.owners], weights: weigh(faces, v.owners, v.learned ?? 0), families: names.size, dimensions }
}

// Read catalogs searched as one: their faces and rows in order, each row's owner shifted past the faces before it; a family
// two of them hold counts once.
export function unionCatalogs(catalogs) {
  const dimensions = catalogs[0]?.dimensions
  if (catalogs.some(c => c.dimensions !== dimensions)) throw new Error('Catalogs of different embedding dimensions')
  const faces = catalogs.flatMap(c => c.faces), vectors = new Float32Array(catalogs.reduce((n, c) => n + c.vectors.length, 0)), weights = new Float32Array(vectors.length / dimensions), owners = []
  let row = 0, base = 0
  for (const c of catalogs) { vectors.set(c.vectors, row); weights.set(c.weights, row / dimensions); row += c.vectors.length; for (const owner of c.owners) owners.push(owner + base); base += c.faces.length }
  return { faces, vectors, owners, weights, families: new Set(faces.map(f => f.family.toLowerCase())).size, dimensions }
}

// A read catalog cut to the faces `keep` accepts, with their rows: one source of a grouped catalog, searched alone.
export function subsetCatalog(catalog, keep) {
  const index = new Map(), faces = [], rows = []
  catalog.faces.forEach((face, i) => { if (keep(face)) { index.set(i, faces.length); faces.push(face) } })
  catalog.owners.forEach((owner, row) => { if (index.has(owner)) rows.push(row) })
  const d = catalog.dimensions, vectors = new Float32Array(rows.length * d)
  rows.forEach((row, i) => vectors.set(catalog.vectors.subarray(row * d, row * d + d), i * d))
  return { faces, vectors, owners: rows.map(row => index.get(catalog.owners[row])), weights: Float32Array.from(rows, row => catalog.weights[row]), families: new Set(faces.map(f => f.familyId)).size, dimensions: d }
}

// A style as URL-safe text: the first 8 hex digits of the model that read it, a dot, then its values as signed bytes in
// base64url (180 characters for 128 numbers). A cosine search reads only direction, so the vector is scaled to fill int8.
export function writeStyle(embedding, modelSha256) {
  if (!validDimensions(embedding?.length)) throw new Error('Invalid embedding dimensions')
  const v = unit(embedding), top = Math.max(...v.map(Math.abs)), bytes = Int8Array.from(v, x => Math.round(x / top * 127))
  return `${modelSha256.slice(0, 8)}.${btoa(String.fromCharCode(...new Uint8Array(bytes.buffer))).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '')}`
}
// { model, embedding }: the model's 8 hex digits, for the caller to compare with its own, and the unit vector.
export function readStyle(text) {
  const [, model, data] = /^([0-9a-f]{8})\.([\w-]{22,1366})$/.exec(text ?? '') ?? []
  if (!data) throw new Error('Invalid style')
  const bytes = Int8Array.from(atob(data.replaceAll('-', '+').replaceAll('_', '/') + '='.repeat((4 - data.length % 4) % 4)), c => c.charCodeAt(0))
  if (!validDimensions(bytes.length)) throw new Error('Invalid style')
  return { model, embedding: unit(bytes) }
}

// Optional typed verdicts shipped with the encoder: weight, italic, script, Google category and fine style class.
export function readHeads(artifact) {
  const h = artifact?.heads, dimensions = artifact?.dimensions
  if (h === undefined) return null
  if (!validDimensions(dimensions)) throw new Error('Invalid embedding dimensions')
  const layer = (value, rows, name) => {
    if (!Array.isArray(value?.weights) || value.weights.length !== rows || value.weights.some(r => !Array.isArray(r) || r.length !== dimensions || !r.every(Number.isFinite)) || !Array.isArray(value.bias) || value.bias.length !== rows || !value.bias.every(Number.isFinite)) throw new Error(`Invalid ${name} head`)
    return { weights: value.weights.map(r => Float32Array.from(r)), bias: Float32Array.from(value.bias) }
  }
  const labelled = (value, name) => {
    if (!Array.isArray(value?.labels) || !value.labels.length || value.labels.some(l => typeof l !== 'string' || !l) || new Set(value.labels).size !== value.labels.length) throw new Error(`Invalid ${name} labels`)
    return { ...layer(value, value.labels.length, name), labels: [...value.labels] }
  }
  if (!Number.isFinite(h?.weight?.scale) || !Number.isFinite(h.weight.offset)) throw new Error('Invalid weight head')
  return { weight: { ...layer(h.weight, 1, 'weight'), scale: h.weight.scale, offset: h.weight.offset }, italic: layer(h.italic, 1, 'italic'),
    script: labelled(h.script, 'script'), category: labelled(h.category, 'category'), fine: labelled(h.fine, 'fine') }
}

const affine = (layer, x) => layer.weights.map((w, i) => w.reduce((sum, v, d) => sum + v * x[d], layer.bias[i]))
const sigmoid = v => 1 / (1 + Math.exp(-v))
const softmax = values => { const top = Math.max(...values), e = values.map(v => Math.exp(v - top)), total = e.reduce((a, b) => a + b); return e.map(v => v / total) }
const ranked = (labels, p) => labels.map((label, i) => ({ label, p: p[i] })).sort((a, b) => b.p - a.p || (a.label < b.label ? -1 : 1))

export function verdict(embedding, heads) {
  const x = unit(embedding)
  return { weight: affine(heads.weight, x)[0] * heads.weight.scale + heads.weight.offset, italic: sigmoid(affine(heads.italic, x)[0]),
    script: ranked(heads.script.labels, softmax(affine(heads.script, x))), category: ranked(heads.category.labels, softmax(affine(heads.category, x))),
    fine: ranked(heads.fine.labels, affine(heads.fine, x).map(sigmoid)) }
}

// One row per family, whichever catalogs hold it: Helvetica is one answer, from Adobe Fonts or from a Mac, at the better of
// its copies, and a repository's Open Sans SemiBold is Open Sans. And a family whose letters are indistinguishable from a higher-ranked one's folds into it when one name
// holds the other's first word (IBM Plex Sans KR under IBM Plex Sans, Ek Mukta with Mukta), never by chains. Indistinguishable
// means the catalog's twins in the query's script, or, in any catalog, one row: the two matched references hold the same
// numbers, as Khmer OS Fasthand's and Khmer OS Freehand's Latin letters do, so they rank alike for every query. Parastoo,
// which borrows Lora's Latin letters, is a font of its own and keeps its row. A group is named by the member whose name sits
// inside the most others and scored by its best-ranked member, as a family is by its best face. `matches` rank best first,
// by score or by use as well (matchReadings). `limit` bounds the groups; later families still join kept ones.
const twinIndex = new WeakMap()
// One row to within rounding: in every shipped catalog, related names' rows match to a cosine of 1e-5 or part by over 5e-4.
// Such rows score within NEAR of each other for any query.
const SAME = 1e-4, NEAR = Math.sqrt(2 * SAME)
const spelled = name => name.toLowerCase().replace(/[\s_-]/g, '')
// A name without its weight and its size: Open Sans SemiBold, DM Sans 9pt. Black and Bold stay: Arial Black and Cooper Black are designs of their own.
const plain = name => spelled(name.replace(/[\s_-]+\d+pt\b/i, '').replace(/([\s_-]+(thin|(extra|ultra|semi|demi)[\s-]?(light|bold)|light|regular|medium|italic|oblique))+$/i, ''))
export function foldTwins(matches, catalog, { script, limit = Infinity } = {}) {
  if (!twinIndex.has(catalog)) twinIndex.set(catalog, new Map())
  const index = twinIndex.get(catalog)
  if (!index.has(script)) {
    // Each family's twins both ways: those it lists and those listing it.
    const twins = new Map(), pair = (a, b) => twins.has(a) ? twins.get(a).add(b) : twins.set(a, new Set([b]))
    for (const [family, list] of new Map(catalog.faces.filter(f => Array.isArray(f.twins?.[script])).map(f => [f.familyId, f.twins[script]]))) for (const twin of list) { pair(family, twin); pair(twin, family) }
    index.set(script, twins)
  }
  const twins = index.get(script), { vectors, dimensions: d } = catalog
  // Unit rows hold a cosine of 1 − SAME or more when their squared distance is 2·SAME or less, which most pairs fail within a few numbers.
  const same = (a, b) => {
    if (!vectors || a.row === undefined || b.row === undefined || Math.abs(a.score - b.score) > NEAR) return false
    let far = 0
    for (let i = 0; i < d && far <= 2 * SAME; i++) { const x = vectors[a.row * d + i] - vectors[b.row * d + i]; far += x * x }
    return far <= 2 * SAME
  }
  const named = (a, b) => b.includes(a[0]) || a.includes(b[0])
  // Each group by its first family, its first word and each word of its name. A family meets only the groups its twins
  // head, and of those whose name holds its first word or whose first word its name holds, the ones scoring within NEAR
  // of it: a catalog of 100,000 families folds in one pass.
  const groups = [], names = [], heads = new Map(), called = new Map(), firsts = new Map(), holds = new Map()
  // A list holds group indices by their first families' falling score: the place of the first that scores `score` or less.
  const place = (list, score) => {
    let lo = 0, hi = list.length
    while (lo < hi) { const mid = (lo + hi) >> 1; if (groups[list[mid]][0].score > score) lo = mid + 1; else hi = mid }
    return lo
  }
  const add = (map, key, i) => { const list = map.get(key); if (list) list.splice(place(list, groups[i][0].score), 0, i); else map.set(key, [i]) }
  // The first group in `list` before `found` sharing `match`'s row.
  const near = (list, match, found) => {
    if (list) for (let k = place(list, match.score + NEAR); k < list.length && groups[list[k]][0].score >= match.score - NEAR; k++) if (list[k] < found && same(groups[list[k]][0], match)) found = list[k]
    return found
  }
  const kin = new Set()  // the twins of the families heading a group
  let least = Infinity  // the lowest score heading one
  for (const match of matches) {
    // Past the limit, a family scoring over NEAR below every group joins none but one a twin of its heads.
    if (groups.length >= limit && !(least - match.score <= NEAR) && !kin.has(match.family)) continue
    const words = match.face.family.split(' '), name = plain(match.face.family)
    let found = near(holds.get(words[0]), match, called.get(name) ?? groups.length)
    for (const w of words) found = near(firsts.get(w), match, found)
    for (const twin of twins.get(match.family) ?? []) { const i = heads.get(twin); if (i < found && named(names[i], words)) found = i }
    if (found < groups.length) groups[found].push(match)
    else if (groups.length < limit) {
      if (!heads.has(match.family)) { heads.set(match.family, found); for (const twin of twins.get(match.family) ?? []) kin.add(twin) }
      called.set(name, found)
      names.push(words); groups.push([match]); least = Math.min(least, match.score); add(firsts, words[0], found); for (const w of new Set(words)) add(holds, w, found)
    }
  }
  return groups.map(group => {
    const padded = m => ` ${m.face.family} `, within = m => group.filter(o => padded(o).includes(padded(m))).length
    const shown = group.reduce((best, m) => within(m) > within(best) ? m : best)
    const { score, likely } = group[0]
    return { ...shown, score, ...(likely !== undefined && { likely }), siblings: [...new Set(group.map(m => m.face.family))].filter(name => spelled(name) !== spelled(shown.face.family)) }
  })
}

// Script-aware search: skip fonts that draw none of the scripts the crop may be in, every one the script head gives a
// twentieth or more; when the catalog has none, match style across scripts. The likeliest script alone hid fonts from crops that
// belong to no script: digits read as Cyrillic put Futura, which has none, out of reach (bench/style.md, Digits).
const POSSIBLE = .05
/** The labels of the scripts a crop may be in, likeliest first. */
export const possible = judged => (judged?.script ?? []).filter(({ p = 1 }, i) => !i || p >= POSSIBLE).map(s => s.label)
export const matchCatalog = (embedding, catalog, judged = null) => byScore(drawing([embedding], catalog, judged).matches)
function drawing(embeddings, catalog, judged, lines) {
  const scripts = possible(judged), found = scripts.length ? nearest(embeddings, catalog, scripts, lines) : null
  return found?.matches.length ? found : nearest(embeddings, catalog, null, lines)
}

// One row near a crop may be chance; several of one font seldom are. Each row votes for its family by its likeness, e-fold less
// for every fortieth it falls short, so the nearest rows decide and those they agree with count (bench/style.md, Votes).
const VOTE = 40
// What a picture shows is most likely a font people use. A face of a font met often carries its `level`, the doublings of its
// share of use (scripts/popularity.mjs), and each adds to the font's votes a twenty-second of the doubt, what the best score leaves
// open up to .1: a crop read with certainty is decided by its letters, a doubtful one by use as well, and no use lifts a font
// that looks otherwise. bench/style.md, Use, has the measurements behind both numbers.
const USE = 1 / 22, DOUBT = .1
// The lines of a crop are most often one font, and each adds what it knows; a line in another font, one in a hundred or so, takes
// no more from a family than this share of the line's most voted one (bench/style.md, Lines).
const STRAY = .008
// A crop's matches over its readings (src/clean.mjs), ranked by `likely`: the family's votes, the most voted at the best score
// found, and its use; `score` stays the cosine of its nearest row. `lines` numbers each reading's line: readings of one line
// are ranked by the better, lines by the sum of what each says, and use, known before any, counts once. Families no line votes for
// differ past the ninth decimal, where one engine's logarithm differs from another's: they stand by their score.
export function matchReadings(embeddings, catalog, judged = null, lines = embeddings.map(() => 0)) {
  const { matches, votes, nearest } = drawing(embeddings, catalog, judged, lines), best = Math.max(...nearest), n = votes.length, stray = n > 1 ? STRAY : 0
  const most = votes.map(line => line.reduce((most, v) => Math.max(most, v), 0)), doubt = nearest.reduce((sum, score) => sum + Math.min(1 - score, DOUBT), 0) / n
  const keys = Float64Array.from(matches, (m, i) => Math.round((best + (votes.reduce((sum, line, l) => sum + Math.log(line[i] / most[l] + stray), 0) / VOTE + doubt * USE * (m.face.level ?? 0)) / n) * 1e9))
  matches.forEach((m, i) => { m.likely = keys[i] / 1e9 })
  return falling(matches, keys)
}
// Matches by their whole-numbered keys, the highest first, equal ones by score. A key and its match's place fit one number, and
// numbers sort ten times as fast as a hundred thousand matches do.
function falling(matches, keys) {
  const n = matches.length, high = keys.reduce((high, k) => Math.max(high, k), -Infinity), out = Array.from(keys.map((k, i) => (high - k) * n + i).sort(), k => matches[k % n])
  for (let i = 0, j; i < n; i = j) {
    for (j = i + 1; j < n && out[j].likely === out[i].likely;) j++
    if (j - i > 1) byScore(out.slice(i, j)).forEach((m, k) => { out[i + k] = m })
  }
  return out
}

// `script` skips faces that cannot draw it; faces without declared coverage stay eligible. Each family's match names the
// row, the reference, that scored it.
export const rankCatalog = (embedding, catalog, { script } = {}) => byScore(nearest([embedding], catalog, script && [script]).matches)
const byScore = matches => matches.sort((a, b) => b.score - a.score || (a.family < b.family ? -1 : a.family > b.family ? 1 : 0))
// Each family's best row for any of the embeddings, in the catalog's order; beside them, for each line, the votes of all its rows
// and the line's own best score. A catalog numbers its families once, and finds the faces that draw the asked scripts once.
const numbered = new WeakMap()
function nearest(embeddings, catalog, scripts, lines = embeddings.map(() => 0)) {
  const { dimensions: d, vectors, owners, weights, faces } = catalog
  if (embeddings.some(e => e?.length !== d)) throw new Error('Invalid embedding dimensions')
  if (!numbered.has(catalog)) { const numbers = new Map(); numbered.set(catalog, { family: Int32Array.from(faces, f => numbers.get(f.familyId) ?? (numbers.set(f.familyId, numbers.size), numbers.size - 1)), count: new Set(faces.map(f => f.familyId)).size, drawable: new Map() }) }
  const { family, count, drawable } = numbered.get(catalog), queries = [...new Set(lines)].map(line => embeddings.filter((_, i) => lines[i] === line).map(unit))
  const asked = scripts?.join() ?? '', draws = drawable.get(asked) ?? drawable.set(asked, Uint8Array.from(faces, f => !scripts || !Array.isArray(f.scripts) || scripts.some(s => f.scripts.includes(s)))).get(asked)
  const best = new Float64Array(count).fill(-2), at = new Int32Array(count).fill(-1), sums = queries.map(() => new Float64Array(count)), tops = queries.map(() => -1)
  for (let row = 0; row < owners.length; row++) {
    const owner = owners[row]
    if (!draws[owner]) continue
    const f = family[owner]
    let score = -1
    for (let line = 0; line < queries.length; line++) {
      let near = -1
      for (const query of queries[line]) {
        let a = 0, b = 0, c = 0, e = 0  // four sums side by side: none waits for the one before it
        for (let i = 0, o = row * d; i < d; i += 4, o += 4) { a += query[i] * vectors[o]; b += query[i + 1] * vectors[o + 1]; c += query[i + 2] * vectors[o + 2]; e += query[i + 3] * vectors[o + 3] }
        const sum = a + b + c + e
        if (sum > near) near = sum
      }
      if (near > 1) near = 1
      sums[line][f] += weights[row] * Math.exp(VOTE * (near - 1))
      if (near > tops[line]) tops[line] = near
      if (near > score) score = near
    }
    if (score > best[f] || (score === best[f] && faces[owner].id < faces[owners[at[f]]].id)) { best[f] = score; at[f] = row }
  }
  const matches = [], votes = sums.map(() => [])
  for (const row of at) if (row >= 0) { const face = faces[owners[row]], f = family[owners[row]]; matches.push({ family: face.familyId, score: best[f], face, row }); sums.forEach((sum, line) => votes[line].push(sum[f])) }
  return { matches, votes, nearest: tops }
}
