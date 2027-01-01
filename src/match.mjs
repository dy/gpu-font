// From an image of text to ranked fonts in two calls: load a model and a catalog, then match RGBA crops.
import { readNetwork, inferCPU } from './network.mjs'
import { createNetworkGPU } from './network-gpu.mjs'
import { prepareLine } from './line.mjs'
import { readings, principal } from './clean.mjs'
import { readCatalog, unionCatalogs, embedWindows, matchReadings, foldTwins, sha256, preparationHash, readHeads, verdict } from './catalog.mjs'
import { readReader, readLine } from './reader.mjs'
export { rerank, SHORTLIST, MIN_TEXT } from './sametext.mjs'

// The shipped model, line reader and catalogs, resolved next to this module wherever it is served from. Each URL is a
// literal, so bundlers copy the file.
const MODEL = new URL('../models/encoder/encoder.json', import.meta.url)
export const READER = new URL('../models/reader/reader.json', import.meta.url)
export const catalogs = {
  'google-fonts': new URL('../models/encoder/google-fonts.json', import.meta.url),
  dafont: new URL('../models/encoder/catalogs/dafont.json', import.meta.url),
  'adobe-fonts': new URL('../models/encoder/catalogs/adobe-fonts.json', import.meta.url),
  github: new URL('../models/encoder/catalogs/github.json', import.meta.url),
  'in-use': new URL('../models/encoder/catalogs/in-use.json', import.meta.url),
  debian: new URL('../models/encoder/catalogs/debian.json', import.meta.url),
  fontlibrary: new URL('../models/encoder/catalogs/fontlibrary.json', import.meta.url),
  latinotype: new URL('../models/encoder/catalogs/latinotype.json', import.meta.url),
  whatfontis: new URL('../models/encoder/catalogs/whatfontis.json', import.meta.url),
  'pangram-pangram': new URL('../models/encoder/catalogs/pangram-pangram.json', import.meta.url),
  'apple-system': new URL('../models/encoder/catalogs/apple-system.json', import.meta.url),
  other: new URL('../models/encoder/catalogs/other.json', import.meta.url)
}
// What people meet most, and what the page searches first: Google Fonts and the other catalogs' families in use on the web.
export const popular = [catalogs['google-fonts'], new URL('../models/encoder/catalogs/popular.json', import.meta.url)]

// A file's bytes. Node's fetch cannot open file: URLs, so Node reads those from disk.
async function load(url) {
  const fs = String(url).startsWith('file:') && globalThis.process?.getBuiltinModule?.('node:fs/promises')
  if (fs) return fs.readFile(new URL(url))
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Cannot load ${url}: HTTP ${response.status}`)
  return new Uint8Array(await response.arrayBuffer())
}

// The model on WebGPU, or on the CPU without it; `project` returns one projection per prepared window.
export async function createEncoder(modelUrl = MODEL) {
  const bytes = await load(modelUrl)
  const artifact = JSON.parse(new TextDecoder().decode(bytes)), model = readNetwork(artifact)
  // A catalog only fits the exact model and preparation that indexed it.
  const binding = { encoderSha256: await sha256(bytes), preparationSha256: await preparationHash(artifact.preparation) }
  let gpu = await createNetworkGPU(model).catch(() => null)
  return {
    model, binding, heads: readHeads(artifact), preparation: model.preparation,
    async project(windows) {
      if (gpu) try { return await Promise.all(windows.map(w => gpu.infer(w))) } catch { gpu.destroy(); gpu = null } // A lost device falls back to the CPU.
      return windows.map(w => inferCPU(model, w))
    },
    destroy() { gpu?.destroy(); gpu = null }
  }
}

// The line reader: the characters of a crop's line, for a text to rank the shortlist by (src/sametext.mjs) and for the
// person to correct. `read(imageData)` gives { text, columns, logits } or null when the crop holds no line.
export async function createReader(readerUrl = READER) {
  const model = readReader(JSON.parse(new TextDecoder().decode(await load(readerUrl))))
  return {
    model,
    read(imageData, { deskew = true } = {}) {
      const { status, windows } = prepareLine(imageData, { deskew, sampler: 'line' })
      return status === 'ok' && windows[0].width <= model.maxWidth ? readLine(model, windows[0]) : null
    }
  }
}

// The catalog comes first: it is what callers choose, and the model it was built with rarely changes. Several are searched as one.
export async function createMatcher(catalogUrl = catalogs['google-fonts'], modelUrl = MODEL) {
  // The catalog downloads while the model loads; it is read once the model's hashes are known.
  const data = Promise.all([catalogUrl].flat().map(url => load(url).then(bytes => JSON.parse(new TextDecoder().decode(bytes)))))
  data.catch(() => {})
  const encoder = await createEncoder(modelUrl)
  let catalog
  try { const read = (await data).map(each => readCatalog(each, encoder.binding)); catalog = read.length > 1 ? unionCatalogs(read) : read[0] } catch (error) { encoder.destroy(); throw error }
  // A crop's readings (src/clean.mjs): each line, cleaned, and turned level as well where it stands steep. Each one's unit
  // embedding; null when it holds no text.
  const embedOne = async ({ image }) => {
    const { status, windows } = prepareLine(image, { ...encoder.preparation, deskew: true, sampler: 'windows' })
    return status === 'ok' ? embedWindows(await encoder.project(windows)) : null
  }
  // The crop's embedding, what the heads and the same-text stage compare with: its principal reading's (its first line
  // cleaned, when it was).
  const embed = async imageData => { const read = []; for (const reading of readings(imageData)) { const e = await embedOne(reading); if (e) read.push({ ...reading, e }) } return read.length ? read[principal(read)].e : null }
  return {
    // Scores below it mean the crop's font is probably in no catalog; null when the model ships none.
    threshold: encoder.model.threshold,
    // The model, for `rerank`: it projects the text drawn in each face as it projected the crop.
    encoder,
    embed,
    // Fonts best first, identical designs folded into one entry with their `siblings`; [] when the crop holds no text.
    // A crop is matched line by line, its lines counted together.
    async match(imageData) {
      const read = []
      for (const reading of readings(imageData)) { const e = await embedOne(reading); if (e) read.push({ ...reading, e }) }  // one projection at a time, as the encoder runs them
      if (!read.length) return []
      const embeddings = read.map(r => r.e), judged = encoder.heads ? verdict(embeddings[principal(read)], encoder.heads) : null
      return foldTwins(matchReadings(embeddings, catalog, judged, read.map(r => r.line)), catalog, { script: judged?.script?.[0]?.label })
    },
    destroy: encoder.destroy
  }
}
