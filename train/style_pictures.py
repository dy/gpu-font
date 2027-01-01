"""Faces known by pictures alone: DaFont faces with no font file here, each a class of its own, learnt from what people asked
about them. The forum's identified requests a DaFont face answers (scripts/dafont_forum.py), the line cut from the picture
as train.style_forum cuts it, beside the lines DaFont's own page shows of that face, already prepared for its catalog
(scripts/preview_catalog.py). Its previews train by the maintainer's recorded decision (bench/foundries.json, dafont,
decision.training); Adobe's never do, and no other foundry's.

Threads split by the hash of their id: bucket 0 is the forum's held-out read, as in train.style_forum, and trains nothing
anywhere; bucket 1 is the validation this pack holds, which runs select on; the other eight train. An answer whose name a
family with files carries is left to train.style_forum: that family is the class.

    node scripts/python.mjs -m train.style_pictures          # .data/style/pictures.json and .u8
"""
import base64
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from scripts.corpus import ROOT
from train.encoder_data import save, validate_shard
from train.robustness import read, sha
from train.style_bench import OUT, PINS, load as load_bench
from train.style_forum import BENCH, FORUM, crop, line_of, rows, words
from train.style_screens import HELD_OUT, family_of, script_of, training_families

LEDGER, PREPARED = ROOT/'bench/foundries.json', ROOT/'.data/catalogs/dafont'
GALLERY = 20000  # previews the validation requests are searched among: every answer, and others by the hash of their id
VALIDATION = 1


def bucket(thread):
    return int(hashlib.sha1(str(thread).encode()).hexdigest()[:8], 16) % HELD_OUT


def answered(requests, boxes, known, families, bench=frozenset()):
    """Requests a known DaFont face answers and no family with files does: (request, line, face id, script, role)."""
    out = []
    for r in requests:
        if not r.get('identified') or not r.get('files') or r['id'] in bench or bucket(r['id']) == 0: continue
        answer = r['identified'][0]; url = urlsplit(answer.get('url') or ''); face = 'dafont:face:' + url.path.strip('/').removesuffix('.font')
        found = boxes.get(r['files'][0]['file'])
        if url.netloc != 'www.dafont.com' or face not in known or family_of(answer.get('name'), families) or not found or not found.get('lines'): continue
        line = line_of(found['lines'], parse_qs(url.query).get('text', [''])[0]); script = script_of(line['text']) if line else None
        if script: out.append((r, line, face, script, 'validation' if bucket(r['id']) == VALIDATION else 'request'))
    return out


def gallery_of(ids, answers, size=GALLERY):
    """The validation's answers and as many other faces as fill the gallery, the same ones every time."""
    others = sorted((i for i in ids if i not in answers), key=lambda i: hashlib.sha1(i.encode()).digest())
    return set(answers) | set(others[:max(0, size - len(answers))])


def prepare(images):
    """The crops' windows, as the page prepares a crop."""
    out = subprocess.run(['node', str(ROOT/'scripts/corpus-prepare.mjs')], input=json.dumps(images), text=True, capture_output=True, check=True)
    return json.loads(out.stdout)


def load(): return load_bench('pictures')


def pack(workers=4):
    training = next(s for s in read(LEDGER)['sources'] if s['id'] == 'dafont').get('decision', {}).get('training', {})
    if not training.get('allowed'): raise SystemExit('bench/foundries.json records no decision to train on DaFont\'s previews')
    if not BENCH.exists(): raise SystemExit(f'{BENCH} is missing: without the benchmark threads they would leak into training (scripts/dafont.mjs fetches it)')
    inputs = [(read(f/'inputs.json'), np.memmap(f/'inputs.u8', dtype=np.uint8, mode='r')) for f in sorted(PREPARED.iterdir()) if (f/'inputs.json').exists()]
    lines = {}  # face id -> its prepared lines: (recipe, set, source)
    for k, (manifest, _) in enumerate(inputs):
        for i, s in enumerate(manifest['samples']): lines.setdefault(s['faceId'], []).append((s['recipeId'], k, i))
    windows_of = [{} for _ in inputs]
    for k, (manifest, _) in enumerate(inputs):
        for w in manifest['windows']: windows_of[k].setdefault(w['source'], []).append(w)
    requests = rows(FORUM/'requests.jsonl'); boxes = {b['file']: b for b in rows(FORUM/'boxes.jsonl')}; bench = {t['task_id'] for t in json.loads(BENCH.read_text())}
    picked = answered(requests, boxes, lines, training_families(), bench)
    samples, windows, chunks, offset = [], [], [], 0
    def add(sample, items):
        nonlocal offset
        source = len(samples); samples.append(sample)
        for width, height, raw in items: windows.append({'source': source, 'offset': offset, 'width': width, 'height': height}); chunks.append(raw); offset += len(raw)
    def cut(batch):
        images = []
        for r, line, *_ in batch:
            with Image.open(FORUM/'images'/r['files'][0]['file']) as picture: image = crop(picture.convert('L'), line['box'])
            images.append({'width': image.width, 'height': image.height, 'pixels': base64.b64encode(image.tobytes()).decode()})
        return prepare(images)
    batches = [picked[k:k + 256] for k in range(0, len(picked), 256)]
    with ThreadPoolExecutor(workers) as pool:
        for batch, prepared in zip(batches, pool.map(cut, batches)):
            for (r, line, face, script, role), items in zip(batch, prepared):
                if items: add({'role': role, 'face': face, 'script': script, 'text': line['text'], 'thread': r['id'], 'hinted': bool(words(line['text']) & words(parse_qs(urlsplit(r['identified'][0]['url']).query).get('text', [''])[0]))}, [(w['width'], w['height'], base64.b64decode(w['pixels'])) for w in items])
    classes = sorted({s['face'] for s in samples if s['role'] == 'request'}); gallery = gallery_of(lines, {s['face'] for s in samples if s['role'] == 'validation'}); kept = set(classes)
    for face in sorted(kept | gallery):
        for recipe, k, i in lines[face]:
            shown = recipe == 'provided-v1' and face in gallery
            if face not in kept and not shown: continue
            pixels = inputs[k][1]; add({'role': 'line' if face in kept else 'gallery', 'face': face, 'script': 'Latn', 'recipe': recipe, **({'gallery': True} if shown else {})},
                                       [(w['width'], w['height'], bytes(pixels[w['offset']:w['offset'] + w['width']*w['height']])) for w in windows_of[k].get(i, [])])
    pixels = b''.join(chunks); (OUT/'pictures.u8').write_bytes(pixels); count = lambda role: sum(s['role'] == role for s in samples)
    save(OUT/'pictures.json', {'pins': {p: sha(ROOT/p) for p in PINS}, 'decision': training, 'requestsSha256': sha(FORUM/'requests.jsonl'), 'sha256': sha(OUT/'pictures.u8'), 'faces': classes, 'samples': samples, 'windows': windows,
         'scope': 'DaFont faces answering forum requests, each with the request\'s line and DaFont\'s own preview lines; bucket 1 of the threads is validation, bucket 0 the forum\'s held-out read, in neither.'})
    validate_shard(read(OUT/'pictures.json'), len(pixels))
    print(f'Pictures: {len(classes)} faces, {count("request")} requests to train on, {count("validation")} to validate among {sum(bool(s.get("gallery")) for s in samples)} previews, {count("line")} preview lines, {len(pixels)/2**20:.0f} MB', flush=True)


if __name__ == '__main__': pack()
