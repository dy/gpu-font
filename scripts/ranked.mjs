// Pictures ranked from their saved vectors (scripts/embeddings.mjs) by the page's own code, without the browser: the encoder
// reads a picture once, and a change of the ranking or of a catalog is measured in minutes. `checked` reads a sample through the
// browser as well, and says how many of them come out the same, and how long the page takes.
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads'
import { readCatalog, unionCatalogs, matchReadings, foldTwins, readHeads, verdict, preparationHash, sha256 } from '../src/catalog.mjs'
import { catalogs, popular } from '../src/match.mjs'
import { matchPhotos } from './photos.mjs'

const MODEL = 'models/encoder/encoder.json', FILES = { popular, all: Object.values(catalogs) }
export const encoderHash = async () => createHash('sha256').update(await readFile(MODEL)).digest('hex')
/** What the encoder read of a set's pictures, by id. */
export async function savedReads(set) {
  const lines = (await readFile(`.data/reads/${(await encoderHash()).slice(0, 8)}/${set}.jsonl`, 'utf8')).trim().split('\n')
  return new Map(lines.map(line => JSON.parse(line)).map(r => [r.id, r]))
}

/** A union's numbers in memory every thread reads: All is 100 MB of vectors, and a copy a thread, with the text it was parsed from,
 * filled a gigabyte each. */
async function shared(urls) {
  const bytes = await readFile(MODEL), binding = { encoderSha256: await sha256(bytes), preparationSha256: await preparationHash(JSON.parse(bytes).preparation) }, read = []
  for (const url of urls) read.push(readCatalog(JSON.parse(await readFile(url)), binding))  // one at a time: each one's text goes before the next is read
  const { faces, vectors, owners, weights, dimensions } = unionCatalogs(read), share = (Type, list) => { const held = new Type(new SharedArrayBuffer(list.length * Type.BYTES_PER_ELEMENT)); held.set(list); return held }
  return { faces: faces.map(({ id, familyId, family, scripts, level, twins }) => ({ id, familyId, family, scripts, level, twins })), vectors: share(Float32Array, vectors), owners: share(Int32Array, owners), weights: share(Float32Array, weights), dimensions }
}

/** Each read's rows, { family, name, siblings, score }, best first, in each of the searched catalogs: `popular`, `all`, and
 * `alone`, All by likeness with use left out. A picture with nothing to read has no rows. */
export async function rankReads(reads, searched = ['all'], { limit = 20, threads = 8 } = {}) {
  const out = reads.map(() => Object.fromEntries(searched.map(name => [name, []]))), jobs = reads.flatMap((r, at) => r.e ? [{ e: r.e, principal: r.at, lines: r.lines, at }] : []), unions = {}; let done = 0
  for (const name of new Set(searched.map(name => name === 'popular' ? name : 'all'))) unions[name] = await shared(FILES[name])
  await Promise.all(Array.from({ length: Math.min(threads, jobs.length) }, (_, t) => new Promise((ok, no) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { jobs: jobs.filter((_, i) => i % threads === t), searched, limit, unions } })
    worker.on('message', ({ at, rows }) => { out[at] = rows; if (++done % 1000 === 0) console.error(`ranked ${done} of ${jobs.length}`) }); worker.on('error', no); worker.on('exit', code => code ? no(new Error(`Ranking stopped with ${code}`)) : ok())
  })))
  return out
}

/** Items with an `id` and, for the browser, a `path` and `box`, ranked in All: what matchPhotos gives, from the saved reads. */
export async function readItems(set, items, sample = 300) {
  const saved = await savedReads(set), lost = items.filter(i => !saved.has(i.id) || saved.get(i.id).error || saved.get(i.id).hung)
  if (lost.length) throw new Error(`${lost.length} of the ${set} pictures are not read: node scripts/embeddings.mjs ${set}`)
  const results = (await rankReads(items.map(i => saved.get(i.id)))).map(({ all }, i) => ({ status: saved.get(items[i].id).e ? 'ok' : 'blank', rows: all }))
  const step = Math.max(1, Math.floor(items.length / sample)), picked = items.map((_, i) => i).filter(i => i % step === 0).slice(0, sample)
  const { results: seen, ...from } = await matchPhotos(picked.map(i => items[i])), five = rows => rows.slice(0, 5).map(r => r.family).join()
  const same = picked.filter((i, k) => five(results[i].rows) === five(seen[k].rows)).length, times = seen.map(s => s.ms).sort((a, b) => a - b), at = p => Math.round(times[Math.floor(p * (times.length - 1))])
  return { results, ...from, checked: { pictures: picked.length, same, rule: 'the same first five in the browser, in the same order' }, timeMs: { median: at(.5), p95: at(.95), from: 'image bytes to ranked rows, warm, the checked pictures' } }
}

async function work({ jobs, searched, limit, unions }) {
  const heads = readHeads(JSON.parse(await readFile(MODEL)))
  for (const { e, principal, lines, at } of jobs) {
    const embeddings = e.map(text => new Float32Array(Uint8Array.from(Buffer.from(text, 'base64')).buffer)), judged = verdict(embeddings[principal], heads), script = judged.script[0].label, rows = {}, matches = {}
    for (const name in unions) matches[name] = matchReadings(embeddings, unions[name], judged, lines)
    for (const name of searched) {
      const list = name === 'alone' ? matches.all.map(({ likely, ...m }) => m).sort((a, b) => b.score - a.score) : matches[name]
      rows[name] = foldTwins(list, unions[name === 'popular' ? name : 'all'], { script, limit }).map(r => ({ family: r.family, name: r.face.family, siblings: r.siblings, score: r.score }))
    }
    parentPort.postMessage({ at, rows })
  }
}

if (!isMainThread && workerData?.jobs) await work(workerData)
