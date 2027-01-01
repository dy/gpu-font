"""Digits and punctuation: the same style in glyphs that are not letters. No training text held a mark and few held a digit,
so the model never learnt that a face's ampersand and its lowercase are one style. A family's marks are a pool of their own,
under ISO 15924's code for characters of no one script; a run draws them with `--marks` (train.style, Setup.plan), and
the validation lines packed here are the read: digits alone and marks alone, searched among letters only (cross_read).

    node scripts/python.mjs -m train.style_marks          # .data/style/marks-pools.json, marks.json and marks.u8
"""
import multiprocessing
import random

import numpy as np
from fontTools.ttLib import TTFont

from scripts.corpus import ROOT, font_path
from train.encoder_data import save, validate_shard
from train.robustness import read, sha
from train.style_data import Fonts, Preparer, render

STYLE, SCRIPT = ROOT/'.data/style', 'Zyyy'
DIGITS, MARKS = '0123456789', '&?!@#$%€£§¶*+=()[]{}/«»“”†©®'  # drawn shapes; a stop, a comma or a dash says too little of a style
POOLS = STYLE/'marks-pools.json'


def drawn(font, chars):
    """The characters a font draws: mapped, and with ink of its own (some map a mark to an empty glyph, or all to one box)."""
    boxes = {c: (font.getbbox(c), bytes(font.getmask(c))) for c in chars}
    inked = {c: mask for c, ((left, top, right, bottom), mask) in boxes.items() if right > left and bottom > top and any(mask)}
    same = {}
    for c, mask in inked.items(): same.setdefault(mask, []).append(c)
    return ''.join(c for c in chars if c in inked and len(same[inked[c]]) == 1)


def cover(face):
    """A face's digits and marks, none when its file cannot be read."""
    try:
        with TTFont(font_path(face), lazy=True, fontNumber=0) as tt: known = tt.getBestCmap() or {}
        return face['family'], Fonts(1).render(face, 32, lambda font: drawn(font, [c for c in DIGITS + MARKS if ord(c) in known]))
    except Exception: return face['family'], ''


def pools(workers=6):
    """Each family's own digits and marks, read off its default face and kept beside the face list they belong to."""
    source = sha(STYLE/'faces.json')
    if POOLS.exists() and (held := read(POOLS))['facesSha256'] == source: return held['pools']
    faces = [f for f in read(STYLE/'faces.json')['faces'] if f['default']]
    with multiprocessing.get_context('spawn').Pool(workers) as pool: found = dict(pool.imap_unordered(cover, faces, chunksize=64))
    kept = {family: chars for family, chars in sorted(found.items()) if len(chars) >= 8}
    save(POOLS, {'facesSha256': source, 'pools': kept})
    return kept


def lines(pool, rng):
    """One line of a family's digits and one of its marks, each only when it has enough of them."""
    digits, marks = [c for c in pool if c in DIGITS], [c for c in pool if c not in DIGITS]
    return [(case, ''.join(rng.sample(own, 8))) for case, own in (('digits', digits), ('marks', marks)) if len(own) >= 8]


def pack():
    """The validation families' two lines, clean at 48 pixels: the read is of style across glyphs, not of damage."""
    bench = read(STYLE/'catalog.json')['samples']; families = {s['family'] for s in bench if s['role'] == 'validation'}; held = pools()
    fonts, prepare, samples, windows, chunks, offset = Fonts(), Preparer(), [], [], [], 0
    for index, face in enumerate(read(STYLE/'faces.json')['faces']):
        if not face['default'] or face['family'] not in families or face['family'] not in held: continue
        rng = random.Random(face['id'])
        for case, value in lines(held[face['family']], rng):
            image = fonts.render(face, 48, lambda font: render(font, value, random.Random(0), SCRIPT))
            for w in (drawn_windows := prepare(np.asarray(image, np.uint8))): windows.append({'source': len(samples), 'offset': offset, 'width': w.shape[1], 'height': w.shape[0]}); chunks.append(w.tobytes()); offset += w.size
            if drawn_windows: samples.append({'role': 'validation', 'family': face['family'], 'face': index, 'faceId': face['id'], 'weight': face['weight'], 'italic': face['italic'], 'script': SCRIPT, 'case': case, 'text': value, 'size': 48, 'length': len(value), 'condition': 'clean'})
    prepare.close(); pixels = b''.join(chunks); (STYLE/'marks.u8').write_bytes(pixels)
    manifest = {'facesSha256': sha(STYLE/'faces.json'), 'pins': {p: sha(ROOT/p) for p in ['train/style_marks.py', 'scripts/style-prepare.mjs', 'src/line.mjs', 'src/input.mjs', 'src/prepare.mjs']}, 'sha256': sha(STYLE/'marks.u8'), 'samples': samples, 'windows': windows}
    validate_shard(manifest, len(pixels)); save(STYLE/'marks.json', manifest)
    print('Families with digits or marks', len(held), 'validation lines', {case: sum(s['case'] == case for s in samples) for case in ('digits', 'marks')}, flush=True)


if __name__ == '__main__': pack()
