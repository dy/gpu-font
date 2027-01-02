import test from 'node:test'
import assert from 'node:assert/strict'
import { packVectors } from '../src/references.mjs'
import { centres, homeOf, homesOf, learn, metIn, namesakes, nearestFace, page } from '../scripts/learned.mjs'

const at = (angle, tilt = 0) => { const v = new Float32Array(16); v[0] = Math.cos(angle) * Math.cos(tilt); v[1] = Math.sin(angle) * Math.cos(tilt); v[2] = Math.sin(tilt); return v }

test('the centres of a font\'s crops: one for every so many, each crop in the nearest, the same whichever order they come in', () => {
  const near = Array.from({ length: 8 }, (_, i) => at(i / 100)), far = Array.from({ length: 8 }, (_, i) => at(1.5 + i / 100)), found = centres([...near, ...far], 8)
  assert.equal(found.length, 2); assert.deepEqual(found.map(f => f.members.length), [8, 8])
  for (const { vector } of found) assert.ok(Math.abs(Math.hypot(...vector) - 1) < 1e-6)
  const angles = list => list.map(f => Math.atan2(f.vector[1], f.vector[0]).toFixed(4)).sort()
  assert.deepEqual(angles(found), angles(centres([...far, ...near].reverse(), 8))); assert.deepEqual(angles(found), ['0.0350', '1.5350'])
  assert.equal(centres(near.slice(0, 3), 8).length, 1); assert.equal(centres(Array.from({ length: 200 }, (_, i) => at(i / 70, i / 300)), 8, 12).length, 12)
  assert.equal(centres(Array.from({ length: 24 }, () => at(1)), 8).length, 1)  // one picture over and over is one centre
})

test('a centre goes to the face nearest its weight, upright to upright', () => {
  const faces = [{ id: 'r', weight: 400, style: 'normal' }, { id: 'b', weight: 700, style: 'normal' }, { id: 'i', weight: 400, style: 'italic' }]
  assert.deepEqual([[400, false], [600, false], [300, true], [700, true]].map(([w, i]) => nearestFace(faces, w, i).id), ['r', 'b', 'i', 'i'])
  assert.equal(nearestFace([{ id: 'only' }], 700, true).id, 'only')
})

test('a website\'s font that looks like nothing of DaFont\'s font of its name is another design, when pictures enough say so', () => {
  const face = (id, family) => ({ id, familyId: id, family }), homes = homesOf({ dafont: { faces: [face('d-tiktok', 'Tiktok'), face('d-dusk', 'Dusk'), face('d-once', 'Once')] } }), rows = { 'd-tiktok': [at(0)], 'd-dusk': [at(0), at(1.5)], 'd-once': [at(0)] }
  const shot = (name, angle, site) => ({ name, weight: 400, from: `https://${site}.test`, e: at(angle), shared: true }), far = ['a', 'a', 'b', 'c'].map(site => shot('TikTok Text', 1.4, site))
  const drawn = [...far, shot('Tiktok', .1, 'a'), ...['a', 'b', 'c'].map(site => shot('Dusk Bold', 1.4, site)), shot('Once', 1.5, 'a'), shot('Once', 1.5, 'b')]
  assert.deepEqual(namesakes(drawn, homes, id => rows[id]), ['tiktok'])
  assert.deepEqual(namesakes([...drawn, { ...shot('Once', 1.5, 'c'), shared: false }], homes, id => rows[id]), ['tiktok'])  // another catalog holds that one
})

test('a font is met in the scripts of a twentieth of its crops, kana and kanji together', () => {
  const times = (n, s) => Array(n).fill(s)
  assert.deepEqual(metIn([...times(60, 'Hani'), ...times(38, 'Latn'), ...times(2, 'Cyrl')]), ['Hani', 'Latn'])
  assert.deepEqual(metIn([...times(10, 'Kana'), ...times(90, 'Latn')]), ['Hani', 'Hira', 'Kana', 'Latn'])
  assert.deepEqual(metIn([undefined, 'Latn']), ['Latn'])
})

test('a thread teaches the font its answer links to, and a font no catalog holds from two threads and more, by any house\'s name for it', () => {
  const face = (id, family) => ({ id, familyId: id, family }), held = { 'google-fonts': { faces: [] }, dafont: { faces: [face('d-bauhaus', 'Bauhaus'), face('d-gotham', 'Gotham')] }, 'adobe-fonts': { faces: [face('a-gotham', 'Gotham')] } }, homes = homesOf(held)
  const shown = (name, linked, from = 'thread 1') => homeOf({ name, linked, from }, homes)?.catalog
  assert.deepEqual([shown('Gotham Bold', false), shown('Gotham', true), shown('Bauhaus', false), shown('Bauhaus', true), homeOf({ name: 'Bauhaus', from: 'https://a.test', weight: 400 }, homes)?.catalog], ['adobe-fonts', 'dafont', undefined, 'dafont', 'dafont'])
  const asked = (name, from, angle, more) => ({ name, from: `thread ${from}`, linked: false, e: at(angle), script: 'Latn', url: 'https://makers.test/bauhaus', ...more })
  const empty = { version: 3, kind: 'font-catalog', encoderSha256: 'e'.repeat(64), preparationSha256: 'f'.repeat(64), dimensions: 16 }, rows16 = (source, faces, vectors) => ({ ...empty, source, referenceMethod: 'test', faces, vectors: { ...packVectors(vectors), owners: faces.map((_, i) => i) } })
  const drawn = { 'adobe-fonts': rows16('adobe-fonts', held['adobe-fonts'].faces, [at(.5)]), dafont: rows16('dafont', held.dafont.faces, [at(.3), at(1)]) }
  const { learned, faces, rows, count } = learn([asked('Bauhaus', 1, 0), asked('Bauhaus Heavy', 2, .1), asked('Bauhaus', 3, .9), asked('Bauhaus', 8, 3), asked('Bauhaus', 4, .2, { linked: true }), asked('Bauhaus', 9, 2.5, { linked: true }), asked('GT Rare', 5, 1), asked('Rare', 6, 1), asked('Lone', 10, 1),
    asked('OTS derived font', 7, 1), asked('OTS derived font', 8, 1), asked('OTS derived font', 9, 1)], drawn, { encoderSha256: empty.encoderSha256, preparationSha256: empty.preparationSha256 }, { perThread: 2 })
  assert.deepEqual(faces, [{ id: 'in-use-bauhaus/shown', familyId: 'in-use-bauhaus', family: 'Bauhaus', scripts: ['Latn'], sourceUrl: 'https://makers.test/bauhaus', weight: null, style: null },
    { id: 'in-use-rare/shown', familyId: 'in-use-rare', family: 'GT Rare', scripts: ['Latn'], sourceUrl: 'https://makers.test/bauhaus', weight: null, style: null }])
  // A font once in the catalog stays there: threads a new model finds less alike still teach it, one source is enough, and what looks like nothing of it is still left out.
  const apart = [asked('Mabry', 11, 0), asked('Mabry', 12, Math.acos(.5)), asked('Mabry', 13, 3), asked('Whyte', 0, 1, { from: 'https://a.test', weight: 400 })], named = kept => learn(apart, drawn, { encoderSha256: empty.encoderSha256, preparationSha256: empty.preparationSha256 }, { kept: new Set(kept), perThread: 1 })
  assert.deepEqual(named([]).faces, []); assert.deepEqual([named(['mabry', 'whyte']).faces.map(f => f.family), named(['mabry', 'whyte']).rows.length], [['Mabry', 'Whyte'], 3])
  assert.equal(learn([asked('Lone', 14, 0), asked('Lone', 15, 3), asked('Lone', 16, 1.5)], drawn, { encoderSha256: empty.encoderSha256, preparationSha256: empty.preparationSha256 }, { kept: new Set(['lone']), perThread: 1 }).rows.length, 2)  // none alike: its two nearest
  assert.equal(rows.length, 3); assert.equal(count, 6); assert.deepEqual(learned.dafont.map(r => r.face), ['d-bauhaus'])  // threads 8 and 9 look like nothing of their font
})

test('an answer\'s page is kept without what the answerer typed there', () => {
  assert.equal(page('https://www.dafont.com/road-rage.font?text=My+name'), 'https://www.dafont.com/road-rage.font'); assert.equal(page('https://fonts.google.com/?name=Lora&preview=x'), null)
  assert.equal(page('https:// https://www.myfonts.com/'), null); assert.equal(page(undefined), null)
})
