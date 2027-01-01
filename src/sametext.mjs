// The shortlist set in the crop's own words. A crop's embedding is compared with catalog rows made from fixed reference
// lines; set the shortlist's faces in the crop's text instead and the comparison is letter for letter: on 128 held-out
// photographs first place rose from 43.8% to 64.1% and the top five from 75.8% to 83.6% with the model unchanged
// (bench/photos.md). Each face the page can draw renders the text at the reference sizes, prepared and embedded as any
// crop and as the references are, the sizes averaged; the face's likeness is then the mean of its catalog score and its
// cosine with the crop's embedding, and its use counts on top, once. A line shorter than the encoder's input is enlarged to it
// and its letters are no longer the drawn ones, so its words count for the part of that height it has: at half regardless,
// words of fourteen pixels lowered the websites' first place. The words score higher than the reference lines do, for right
// and wrong faces alike, so a face the page cannot draw is taken to gain what the drawn ones gain on average: left at its
// catalog score, Times New Roman and Futura lost their own crops to the look-alikes Google Fonts serves (bench/reader.md, Websites).
import { prepareLine } from './line.mjs'
import { embedWindows, unit } from './catalog.mjs'
import { SIZES } from './references.mjs'

export const MIN_TEXT = 2   // characters a text needs before it ranks anything
export const SHORTLIST = 30 // rows set in the text; the rest keep their order after them

/** `rows` as the catalog ranked them (each with `score`, and `likely` where use counts); `draw(row, text, size)` gives the row's face drawing `text` at `size`
 * as ImageData, or null when the page cannot draw that face; `height` is the line's in the crop, in pixels, the encoder's own
 * when it is not known. The first `limit` rows return sorted by `combined`, the mean of catalog and text score (nearer the
 * catalog's for a short line) plus what use adds, each with `textScore` (null when undrawable); the rows past the limit follow unchanged. */
export async function rerank(rows, text, { embedding, encoder, draw, height = encoder.preparation.height, limit = SHORTLIST }) {
  const words = typeof text === 'string' ? text.trim() : ''
  if (words.length < MIN_TEXT || !rows.length) return rows
  const query = unit(embedding), head = rows.slice(0, limit)
  const texts = await Promise.all(head.map(async row => {
    const sum = new Float32Array(query.length); let drawn = 0
    for (const size of SIZES) {
      const image = await draw(row, words, size)
      if (!image) break
      const { status, windows } = prepareLine(image, { ...encoder.preparation, deskew: true, sampler: 'windows' })
      if (status !== 'ok') continue
      const vector = unit(embedWindows(await encoder.project(windows)))
      for (let i = 0; i < sum.length; i++) sum[i] += vector[i]
      drawn++
    }
    if (!drawn) return null
    const reference = unit(sum); let textScore = 0
    for (let i = 0; i < query.length; i++) textScore += query[i] * reference[i]
    return Math.max(-1, Math.min(1, textScore))
  }))
  const gains = head.flatMap((row, i) => texts[i] === null ? [] : [texts[i] - row.score]), gain = gains.reduce((a, b) => a + b, 0) / (gains.length || 1), part = Math.min(1, height / encoder.preparation.height) / 2
  return head.map((row, i) => ({ ...row, textScore: texts[i], combined: (row.likely ?? row.score) + (texts[i] === null ? gain : texts[i] - row.score) * part }))
    .sort((a, b) => b.combined - a.combined || b.score - a.score).concat(rows.slice(limit))
}
