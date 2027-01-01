import test from 'node:test'
import assert from 'node:assert/strict'
import { centres, metIn, nearestFace } from '../scripts/learned.mjs'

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

test('a font is met in the scripts of a twentieth of its crops, kana and kanji together', () => {
  const times = (n, s) => Array(n).fill(s)
  assert.deepEqual(metIn([...times(60, 'Hani'), ...times(38, 'Latn'), ...times(2, 'Cyrl')]), ['Hani', 'Latn'])
  assert.deepEqual(metIn([...times(10, 'Kana'), ...times(90, 'Latn')]), ['Hani', 'Hira', 'Kana', 'Latn'])
  assert.deepEqual(metIn([undefined, 'Latn']), ['Latn'])
})
