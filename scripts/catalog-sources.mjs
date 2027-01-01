import { readCatalog, rowBytes } from '../src/catalog.mjs'
import { namedWeight } from './preview-lib.mjs'
import { normalize } from './photos.mjs'
import { cuts, given } from './screens.mjs'

/** A captured face states no weight; its style's name does, the words of the family's own name
 * apart: Arial Black is Arial at 900, Supersize Black a family. An italic named no weight is regular. */
export function weighed(face) {
  if (face.weight != null || !face.styleName) return face
  const own = new Set(face.family.toLowerCase().split(/\s+/)), style = face.styleName.split(/\s+/).filter(word => !own.has(word.toLowerCase())).join(' ')
  return { ...face, weight: namedWeight(style) ?? (/^(italic|oblique)$/i.test(style) ? 400 : null) }
}

// A weight's name that is a family's: nobody calls these Arial and Cooper.
const OWN = new Set(['arialblack', 'cooperblack'])
/** A catalog with each typeface one family. Font files split one by weight, optical size or being variable ("Gilroy-Bold", "DM Sans
 * 24pt", "Acumin Variable"), and a font in parts ranks below one in one piece. Such a name joins the family it is cut from when
 * `held` has it, the names of every catalog by their normalized ones, or two names of this one do; a name in `official` stays. An
 * italic its file's name alone tells is one. Faces keep their ids. */
export function gathered(data, held, official = new Set()) {
  const names = [...new Set(data.faces.map(f => f.family))], spelled = new Map(names.map(name => [normalize(name), name])), parts = new Map(), ids = new Map(data.faces.map(f => [normalize(f.family), f.familyId]))
  for (const name of names) for (const cut of cuts(name).slice(1)) parts.set(normalize(cut), (parts.get(normalize(cut)) ?? 0) + 1)
  const family = new Map(names.map(name => {
    const key = normalize(name), stem = OWN.has(key) || official.has(key) ? null : cuts(name).slice(1).filter(cut => held.has(normalize(cut)) || parts.get(normalize(cut)) > 1).at(-1)
    return [name, stem ? spelled.get(normalize(given(stem))) ?? held.get(normalize(given(stem))) ?? given(stem) : given(name)]
  })), moved = new Map()
  // The joined family goes by the id of the one already so called, else of its first part.
  for (const { family: name, familyId } of data.faces) { const key = normalize(family.get(name)); if (!ids.has(key)) ids.set(key, familyId); moved.set(familyId, family.get(name) === name ? familyId : ids.get(key)) }
  const faces = data.faces.map(face => {
    const name = family.get(face.family), stem = name === face.family ? null : cuts(face.family).slice(1).find(cut => normalize(given(cut)) === normalize(name)), added = stem ? face.family.slice(stem.length).replace(/^[\s_-]+/, '') : '', weight = namedWeight(added)
    const own = weight !== null && (face.weight ?? 400) === 400 ? { weight, styleName: /^(regular|normal)?$/i.test(face.styleName ?? '') ? added : face.styleName } : {}
    const style = own.styleName ?? face.styleName, slope = /(italic|oblique)$/i.test(face.id) && face.style === 'normal' ? { style: 'italic', styleName: /ital|obli/i.test(style) ? style : `${style ?? ''} Italic`.replace(/^(regular|normal)? /i, '') } : {}
    const twins = face.twins && Object.fromEntries(Object.entries(face.twins).map(([script, list]) => [script, [...new Set(list.map(id => moved.get(id) ?? id))].filter(id => id !== moved.get(face.familyId))]).filter(([, list]) => list.length))
    const { twins: _, ...rest } = face
    return { ...rest, familyId: moved.get(face.familyId), family: name, ...own, ...slope, ...(twins && Object.keys(twins).length && { twins }) }
  })
  return { ...data, faces }
}

// Combine reference batches by their documented source, preserving genuine faces.
export function sourceCatalogs(inputs, binding) {
  const groups = new Map(), names = { 'google-fonts': 'Google Fonts', fontshare: 'Fontshare', myfonts: 'MyFonts', velvetyne: 'Velvetyne' }
  for (const { catalog, records } of inputs) {
    readCatalog(catalog, binding)
    const byId = new Map(records.map(r => [r.id, r])), raw = Buffer.from(catalog.vectors.data, 'base64'), size = rowBytes(catalog.vectors, catalog.dimensions), { encoding } = catalog.vectors
    for (const [owner, face] of catalog.faces.entries()) {
      const references = face.referenceIds?.map(id => byId.get(id))
      if (!references?.length || references.some(r => !r || r.faceId !== face.id || !/^[a-z][a-z0-9-]*$/.test(r.source?.key))) throw new Error('Missing reference source')
      const source = references[0].source
      if (references.some(r => r.source.key !== source.key)) throw new Error('Conflicting reference sources')
      if (!groups.has(source.key)) groups.set(source.key, { name: names[source.key] || source.name, faces: new Map(), manifests: new Set(), dimensions: catalog.dimensions })
      if (groups.get(source.key).dimensions !== catalog.dimensions) throw new Error('Source catalogs of different embedding dimensions')
      const group = groups.get(source.key), rows = catalog.vectors.owners.flatMap((o, i) => o === owner ? [i] : [])
      const entry = { face, encoding, data: Buffer.concat(rows.map(i => raw.subarray(i * size, (i + 1) * size))).toString('base64'), scales: rows.map(i => catalog.vectors.scales[i]) }
      if (group.faces.has(face.id) && JSON.stringify(group.faces.get(face.id)) !== JSON.stringify(entry)) throw new Error('Conflicting source face: ' + face.id)
      group.faces.set(face.id, entry); group.manifests.add(catalog.sourceManifestSha256)
    }
  }
  return [...groups].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([id, group]) => {
    const faces = [], chunks = [], scales = [], owners = [], encodings = new Set([...group.faces.values()].map(entry => entry.encoding))
    if (encodings.size !== 1) throw new Error('Source catalogs pack their vectors differently')
    for (const [owner, [, entry]] of [...group.faces].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).entries()) {
      faces.push(weighed(entry.face)); chunks.push(Buffer.from(entry.data, 'base64')); scales.push(...entry.scales); owners.push(...entry.scales.map(() => owner))
    }
    const data = { version: 3, kind: 'font-catalog', ...binding, dimensions: group.dimensions, source: id, sourceManifests: [...group.manifests].sort(), faces,
      vectors: { encoding: [...encodings][0], shape: [owners.length, group.dimensions], data: Buffer.concat(chunks).toString('base64'), scales, owners } }
    readCatalog(data, binding)
    return { id, name: group.name, data }
  })
}
