import test from 'node:test'
import assert from 'node:assert/strict'
import { gathered, sourceCatalogs, weighed } from '../scripts/catalog-sources.mjs'
import { normalize } from '../scripts/photos.mjs'
import { readCatalog, rankCatalog, pack } from '../src/catalog.mjs'

const binding = { encoderSha256: 'encoder', preparationSha256: 'preparation' }
function batch(id, source, dimension, width = 128) {
  const vector = Buffer.alloc(width); vector[dimension] = 127
  return { catalog: { version: 2, kind: 'font-catalog', ...binding, dimensions: width, referencesPerFace: 1, sourceManifestSha256: id,
    faces: [{ id, familyId: id, family: id, referenceIds: [id + '-words'] }],
    vectors: { encoding: 'int8-base64', shape: [1, width], data: vector.toString('base64'), owners: [0], scales: [1 / 127] } },
  records: [{ id: id + '-words', faceId: id, source: { key: source, name: source } }] }
}
test('source collections merge batches, remap owners and deduplicate identical faces without losing scores', () => {
  const a = batch('a', 'fontshare', 0), b = batch('b', 'fontshare', 1), c = batch('c', 'myfonts', 2), original = structuredClone([a, b, c])
  const result = sourceCatalogs([b, c, a, a], binding)
  assert.deepEqual(result.map(c => [c.id, c.name, c.data.faces.map(f => f.id)]), [['fontshare', 'Fontshare', ['a', 'b']], ['myfonts', 'MyFonts', ['c']]])
  assert.deepEqual(result, sourceCatalogs([c, a, b], binding))
  for (const [dimension, family] of [[0, 'a'], [0, 'a'], [1, 'b'], [0, 'a']]) {
    const query = new Float32Array(128); query[dimension] = 1
    assert.deepEqual(rankCatalog(query, readCatalog(result[0].data, binding)).map(m => [m.family, m.score]), [[family, 1], [family === 'a' ? 'b' : 'a', 0]])
  }
  assert.deepEqual([a, b, c], original); assert.deepEqual(sourceCatalogs([], binding), [])
  assert.equal(readCatalog(sourceCatalogs([a], binding)[0].data, binding).families, 1)
})
test('source grouping rejects conflicting identities, unknown sources and incompatible encoder bytes', () => {
  const a = batch('a', 'fontshare', 0)
  assert.throws(() => sourceCatalogs([a, batch('a', 'fontshare', 1)], binding), /Conflicting source face/)
  for (const change of [b => b.records = [], b => b.records[0].faceId = 'wrong', b => b.records[0].source.key = '../fontshare', b => b.catalog.encoderSha256 = 'old']) {
    const bad = structuredClone(a); change(bad); assert.throws(() => sourceCatalogs([bad], binding))
  }
  const bad = structuredClone(a)
  bad.catalog.faces[0].referenceIds.push('other'); bad.records.push({ id: 'other', faceId: 'a', source: { key: 'myfonts' } })
  assert.throws(() => sourceCatalogs([bad], binding), /Conflicting reference sources/)
})
test('4-bit batches merge row by row and keep their encoding; one source packed two ways rejects', () => {
  const four = (id, source, dimension) => {
    const b = batch(id, source, dimension), values = new Int8Array(128); values[dimension] = 7
    b.catalog.vectors = { ...b.catalog.vectors, encoding: 'int4-base64', data: Buffer.from(pack(values, 4)).toString('base64'), scales: [1 / 7] }
    return b
  }
  const [merged] = sourceCatalogs([four('b', 'fontshare', 1), four('a', 'fontshare', 0)], binding), [eight] = sourceCatalogs([batch('b', 'fontshare', 1), batch('a', 'fontshare', 0)], binding)
  assert.equal(merged.data.vectors.encoding, 'int4-base64')
  assert.equal(Buffer.from(merged.data.vectors.data, 'base64').length, 2 * 64)
  const query = new Float32Array(128); query[1] = 1
  assert.deepEqual(rankCatalog(query, readCatalog(merged.data, binding)), rankCatalog(query, readCatalog(eight.data, binding)))
  assert.throws(() => sourceCatalogs([four('a', 'fontshare', 0), batch('b', 'fontshare', 1)], binding), /differently/)
})
test('a grouped catalog takes its sources\' embedding width, 64 as well as 128, and rejects a mix', () => {
  const [merged] = sourceCatalogs([batch('b', 'fontshare', 1, 64), batch('a', 'fontshare', 0, 64)], binding)
  assert.deepEqual([merged.data.dimensions, merged.data.vectors.shape], [64, [2, 64]])
  const query = new Float32Array(64); query[1] = 1
  assert.deepEqual(rankCatalog(query, readCatalog(merged.data, binding)).map(m => [m.family, m.score]), [['b', 1], ['a', 0]])
  assert.throws(() => sourceCatalogs([batch('a', 'fontshare', 0, 64), batch('b', 'fontshare', 1)], binding), /dimensions/)
})
test('a captured face takes the weight its style\'s name states, the family\'s own words apart', () => {
  for (const [family, styleName, weight] of [['Arial', 'Arial Black', 900], ['210 Supersize Black', '210 Supersize Black', null], ['Abril Text', 'Abril Text Bold', 700], ['Corundum Text', 'Corundum Text Bold Roman', 700],
    ['Avenir', 'Avenir LT Pro 95 Black', 900], ['FF Meta', 'Meta Pro Book', 350], ['Univers', 'Univers LT Pro 57 Condensed', 400], ['Wigwag', 'Wigwag Deluxe', null]]) assert.equal(weighed({ family, styleName, weight: null }).weight, weight, styleName)
  assert.equal(weighed({ family: 'A', styleName: 'A Bold', weight: 650 }).weight, 650)  // one stated stands
  assert.equal(weighed({ family: 'A', styleName: null, weight: null }).weight, null)
})

test('a typeface its files split by weight, optical size or being variable is one family', () => {
  const face = (family, style = 'Regular', weight = 400, file = `${family}-${style}`) => ({ id: `x-${family}/${file}`, familyId: `x-${family}`, family, styleName: style, weight, style: 'normal' })
  const read = (faces, held = [], official = []) => gathered({ faces }, new Map(held.map(name => [normalize(name), name])), new Set(official.map(normalize))).faces
  const gilroy = read([face('Gilroy-Bold'), face('Gilroy-Medium'), face('Lone Light', 'Light', 300)])
  assert.deepEqual(gilroy.map(f => [f.family, f.styleName, f.weight]), [['Gilroy', 'Bold', 700], ['Gilroy', 'Medium', 500], ['Lone Light', 'Light', 300]], 'two parts make a family, one alone keeps its name')
  assert.equal(new Set(gilroy.slice(0, 2).map(f => f.familyId)).size, 1); assert.deepEqual(gilroy.map(f => f.id), ['x-Gilroy-Bold/Gilroy-Bold-Regular', 'x-Gilroy-Medium/Gilroy-Medium-Regular', 'x-Lone Light/Lone Light-Light'])
  const own = read([face('Inter 18pt', 'Black', 900), face('Acumin Variable'), face('Acumin'), face('proxima-nova-black')], ['Inter', 'Acumin', 'Proxima Nova'])
  assert.deepEqual(own.map(f => [f.family, f.weight]), [['Inter', 900], ['Acumin', 400], ['Acumin', 400], ['Proxima Nova', 900]], 'spelled as another catalog spells it'); assert.equal(own[1].familyId, 'x-Acumin')
  assert.deepEqual(read([face('Arial Black'), face('Cooper Black'), face('Archivo Black')], ['Arial', 'Cooper', 'Archivo'], ['Archivo Black']).map(f => f.family), ['Arial Black', 'Cooper Black', 'Archivo Black'], 'some are families of their own')
  assert.equal(read([face('Circular Std')])[0].family, 'LL Circular')
  assert.deepEqual(read([face('Circular Std', 'Black', 900, 'CircularStd-BlackItalic')]).map(f => [f.style, f.styleName]), [['italic', 'Black Italic']], 'an italic its file tells')
  const twins = read([{ ...face('Solo Light'), twins: { Latn: ['x-Solo Bold', 'x-Other'] } }, face('Solo Bold'), face('Other')])
  assert.deepEqual(twins[0].twins, { Latn: ['x-Other'] }, 'no family is its own twin')
})
