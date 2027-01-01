import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { rankReads, encoderHash } from '../scripts/ranked.mjs'
import { readCatalog, preparationHash } from '../src/catalog.mjs'

test('a saved read ranks as the page ranks it: a face\'s own row names its family first; a blank picture has no rows', async () => {
  const encoder = JSON.parse(await readFile('models/encoder/encoder.json', 'utf8'))
  const catalog = readCatalog(JSON.parse(await readFile('models/encoder/google-fonts.json', 'utf8')), { encoderSha256: await encoderHash(), preparationSha256: await preparationHash(encoder.preparation) })
  const row = catalog.owners.findIndex(owner => catalog.faces[owner].family === 'Lora'), vector = catalog.vectors.slice(row * catalog.dimensions, (row + 1) * catalog.dimensions)
  const [read, blank] = await rankReads([{ e: [Buffer.from(vector.buffer).toString('base64')], at: 0 }, { blank: true }], ['popular'], { limit: 5, threads: 1 })
  assert.equal(read.popular[0].name, 'Lora'); assert.ok(read.popular[0].score > .999); assert.equal(read.popular.length, 5)
  assert.deepEqual(blank, { popular: [] })
})
