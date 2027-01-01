"""Style encoder: identity per face, letter-by-letter style geometry and typed style heads, on fresh text every step.

One embedding serves swappable catalogs. Training signal:
  identity  margin softmax over face proxies; twins (closer than the renderer noise) share the target
  geometry  the view's similarity profile over all faces matches the letter-by-letter distance profile
  heads     weight, italic, script, Google category and fine class from the embedding
Selection uses the benchmark's development families only; the test families stay held out.
"""
import argparse
import csv
import re
import random
import shutil
import time
import unicodedata
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.corpus import ROOT, CACHE
from scripts.google_listing import LISTING, OLD_WEIGHTS, labelled, style_name
from train.encoder_data import save, SPLIT
from train.robustness import read, sha
from train.style_data import Stream, pools as make_pools, tensors
from train.style_teacher import glyph_sets, teacher, bound, OUT as STYLE
from train.style_fonts import training_families, open_role, designs
from train.style_catalog import load as load_references, vectors as reference_vectors
from train.style_bench import load as load_bench
from train.style_pictures import load as load_pictures
from train.style_marks import SCRIPT as MARKED, pools as mark_pools
from train.ten import batch
from train.ten_model import Classifier, export, export_clusters, clustered, clusters_of, plain_state, load_export, pack_bits, widen, ARCHITECTURES, CORPUS_ARCH, LARGE_ARCH

DIMENSIONS = 128
CATEGORIES = ['SANS_SERIF', 'SERIF', 'DISPLAY', 'HANDWRITING', 'MONOSPACE']
CLASSES = ('/Sans/', '/Serif/', '/Slab/', '/Script/', '/Monospace/')
SCALE, MARGIN, TEACHER_T, STUDENT_T, DRAWN_T, VIEW_T = 30.0, .15, .02, .05, .08, .05
DISTILL = 10.0  # a cosine distance in [0, 2] weighed against identity's cross-entropy
REJECTION_FLOOR = .3  # the least present coverage minus absent acceptance a shipped rejection threshold must reach


def taxonomy(families):
    """Google's own style labels: METADATA category per family, weighted fine-class tags (multi-label)."""
    folder = {f['id']: f['folder'] for f in families if 'metadataBlob' in f}; names = {f['family']: f['id'] for f in families}  # open families have no METADATA
    category = {}
    for fid, path in folder.items():
        m = re.search(r'category:\s*"(\w+)"', (CACHE/path/'METADATA.pb').read_text())
        if m and m.group(1) in CATEGORIES: category[fid] = CATEGORIES.index(m.group(1))
    tags = {}
    for name, _, tag, weight in csv.reader(open(STYLE/'google-tags.csv')):
        if name in names and tag.startswith(CLASSES): tags.setdefault(names[name], {})[tag] = float(weight)/100
    counts = {}
    for t in tags.values():
        for tag in t: counts[tag] = counts.get(tag, 0) + 1
    fine = sorted(tag for tag, n in counts.items() if n >= 20)
    return category, {f: np.array([t.get(tag, 0) for tag in fine], np.float32) for f, t in tags.items()}, fine


def themes(families):
    """Google's theme tags weighted at least 50 (Brush, Blackletter, Pixel…): reported, never trained."""
    names = {f['family']: f['id'] for f in families}; out = {}
    for name, _, tag, weight in csv.reader(open(STYLE/'google-tags.csv')):
        if name in names and tag.startswith('/Theme/') and float(weight) >= 50: out.setdefault(names[name], set()).add(tag)
    return out


def adapt_heads(state, scripts, fine, current):
    """A checkpoint's heads for this setup's labels: script and tag rows both know carry over by name, labels new to this
    setup (scripts the open fonts brought) keep their fresh initialization; the other heads copy as they are."""
    out = dict(current)
    for name, old, new in [('script', state['scripts'], scripts), ('fine', state['fine'], fine)]:
        for key in ('weight', 'bias'):
            tensor = out[f'{name}.{key}'].clone(); source = state['heads'][f'{name}.{key}']
            for i, label in enumerate(new):
                if label in old: tensor[i] = source[old.index(label)]
            out[f'{name}.{key}'] = tensor
    for key, value in state['heads'].items():
        if not key.startswith(('script.', 'fine.')): out[key] = value
    return out


class Heads(nn.Module):
    """Typed verdicts read from the normalized embedding; shipped beside the encoder."""
    def __init__(self, scripts, fine, dimensions=DIMENSIONS):
        super().__init__(); self.script_labels = list(scripts); self.fine_labels = list(fine)  # the labels behind each output, the checkpoint's own
        self.weight = nn.Linear(dimensions, 1); self.italic = nn.Linear(dimensions, 1)
        self.script = nn.Linear(dimensions, len(scripts)); self.category = nn.Linear(dimensions, len(CATEGORIES)); self.fine = nn.Linear(dimensions, len(fine))

    def forward(self, e):
        return {'weight': self.weight(e)[:, 0]*300 + 400, 'italic': self.italic(e)[:, 0], 'script': self.script(e), 'category': self.category(e), 'fine': self.fine(e)}


def embed_views(model, pixels, sizes, owners, count):
    w = F.normalize(model(pixels, sizes), dim=1); keep = owners >= 0
    return F.normalize(torch.zeros(count, w.shape[1], device=w.device).index_add(0, owners[keep], w[keep]), dim=1)


def references(model, source='pillow', device='mps'):
    """Catalog vectors per (face, kind) from FreeType ('pillow') or Chromium ('browser') reference lines, or both
    averaged ('mixed'): screenshots come mostly from browsers, which draw strokes slightly heavier than FreeType."""
    embed = lambda m, p, s: embed_manifest(model, m, p, s, device)
    sets = [reference_vectors(embed, *load_references(name)) for name in {'pillow': ['references'], 'browser': ['references-browser'], 'mixed': ['references', 'references-browser']}[source]]
    merged = {}
    for vectors, keys in sets:
        for v, k in zip(vectors, keys): merged.setdefault(k, []).append(v)
    keys = sorted(merged); rows = np.stack([np.mean(merged[k], 0) for k in keys])
    return rows/np.linalg.norm(rows, axis=1, keepdims=True), keys


def dimensions_of(state):
    """A checkpoint's embedding width: its head's output rows."""
    return int(state['state']['head.weight'].shape[0])


def architecture_of(state):
    """A checkpoint's encoder architecture; runs before architectures were recorded kept a `large` flag."""
    return state.get('architecture') or (LARGE_ARCH if state.get('large') else CORPUS_ARCH)


def benchmark_of(roles):
    """Where a run is measured: the frozen benchmark holds out its development and test families, so a run that trained
    on either is read on the catalog benchmark's test role instead, fresh text for every family."""
    return 'catalog' if {'development', 'test'} & set(roles) else 'bench'


def run_benchmark(run):
    return benchmark_of(read(ROOT/'.data/style'/run/'progress.json')['roles'])


def embed_manifest(model, manifest, pixels, sources, device='mps'):
    """Stored windows -> one normalized vector per source (normalize windows, average, normalize: the browser rule)."""
    mapping = {s: i for i, s in enumerate(sources)}; ids = [i for i, w in enumerate(manifest['windows']) if w['source'] in mapping]
    out = torch.zeros(len(sources), model.head.out_features, device=device); model.eval()
    with torch.no_grad():
        for n, start in enumerate(range(0, len(ids), 128)):  # 512 at once take four gigabytes of activations
            chunk = ids[start:start + 128]; x, sizes = batch(pixels, manifest['windows'], chunk)
            w = F.normalize(model(x.to(device), sizes.to(device)), dim=1)
            out.index_add_(0, torch.tensor([mapping[manifest['windows'][i]['source']] for i in chunk], device=device), w)
            if device == 'mps' and n % 8 == 7: torch.mps.synchronize()  # a busy GPU falls behind, and every queued batch holds its pixels
    return F.normalize(out, dim=1).cpu().numpy()


def nearest(distance, floor, count=16, block=1024):
    """Each face's nearest other faces and how many faces have a twin (another face closer than the renderer's noise),
    a block of rows at a time."""
    n = len(distance); out = np.zeros((n, min(count, n - 1)), np.int64); twinned = 0
    for a in range(0, n, block):
        rows = distance[a:a + block].float(); own = torch.arange(len(rows), device=rows.device)
        twinned += int(((rows < floor).sum(1) > 1).sum()); rows[own, own + a] = float('inf')
        out[a:a + block] = rows.topk(out.shape[1], largest=False).indices.cpu().numpy()
    return out, twinned


def confusions(proxies, setup, count=16, block=1024):
    """Each training face's nearest other faces by the model's own proxies, twins and itself left out: the designs the
    model confuses it with now, beside the teacher's nearest by letter distance."""
    P = F.normalize(proxies.detach()[:len(setup.distance)], dim=1); n = len(P); out = np.zeros((n, min(count, n - 1)), np.int64)
    for a in range(0, n, block):
        rows = P[a:a + block] @ P.T
        rows[setup.distance[a:a + block].float() < setup.floor] = -float('inf'); own = torch.arange(len(rows), device=rows.device); rows[own, own + a] = -float('inf')
        out[a:a + block] = rows.topk(out.shape[1]).indices.cpu().numpy()
    return out


def twin_rows(setup, faces):
    """A batch's rows of pair distances, and its twins among all faces: closer than the renderer's noise, a face its own.
    Faces known by pictures alone come after the measured ones: their distance to every other face is unknown."""
    n = len(setup.distance); measured = faces < n
    if len(setup.position) == n: rows = setup.distance[faces].float()
    else:
        rows = torch.full((len(faces), len(setup.position)), float('inf'), device=setup.distance.device)
        rows[measured, :n] = setup.distance[faces[measured]].float()
    near = rows < setup.floor; near[torch.arange(len(faces), device=rows.device), faces] = True
    return rows, near


def served_weights(faces):
    """The faces with Google's own weights and slopes on its static files, which state 250 for Thin and 275 for ExtraLight
    in their own tables (scripts/google_listing.py): the labels the catalog carries. Drawing is untouched: a static file
    has no axes, and a variable one keeps its own weight."""
    known = {f['id'] for f in read(ROOT/'bench/corpus.json')['families']}
    entries = [{'id': f['id'], 'familyId': f['family'], 'weight': f['weight'], 'style': 'italic' if f['italic'] else 'normal'} for f in faces if f['family'] in known]
    served = {e['id']: (e['weight'], e['style'] == 'italic') for e in labelled(entries, set())}
    return [{**f, 'weight': served[f['id']][0], 'italic': served[f['id']][1]} if f['id'] in served else {**f, 'weight': OLD_WEIGHTS.get(f['weight'], f['weight'])} for f in faces]


# The device's share of a 32 GB budget while training: a step's activations with gradients, the distillation teacher's forward and
# the allocator's cached blocks take 10 to 11 GB, the pair distances 1 to 2; the processes' own memory (trainer, data workers) about 12.
DEVICE_GB = 16
PARTS = 2  # shares a step's batch is taken in: 13 GB on the device for 192 views; 4 hold it to 5 GB, a step a third slower
REPORT = 250  # steps between the losses a run prints


class Setup:
    """Faces, labels, teacher geometry and twins for a chosen set of training families. `pictured`: faces with no font file,
    known by pictures alone (train.style_forum pictures), each a class of its own after the measured faces: never drawn,
    no weight, slope or distance claimed for them."""
    def __init__(self, roles, device='mps', pictured=()):
        families = training_families(); self.split = read(SPLIT); self.faces = served_weights(read(STYLE/'faces.json')['faces']); self.designs = designs(families)
        self.sets = glyph_sets(families); self.pools = make_pools(families, self.sets)
        # Scripts are those the teacher was built for; an inventory that grew since then (more families of a script) waits for a rebuild.
        self.scripts = [s for s in sorted(self.sets) if (STYLE/f'teacher-{s}.npz').exists()]; unbuilt = sorted(set(self.sets) - set(self.scripts))
        if unbuilt: print(f"Scripts without a teacher, left out until `train.style_teacher build`: {', '.join(unbuilt)}", flush=True)
        self.category, self.fine_labels, self.fine = taxonomy(families); self.themes = themes(families)
        self.floor = read(STYLE/'noise-floor.json')['median']
        self.train = [i for i, f in enumerate(self.faces) if self.role(f['family']) in roles and self.pools.get(f['family'])]
        measured = list(self.train); start = len(self.faces); self.pictured = {id: start + k for k, id in enumerate(pictured)}
        self.faces = self.faces + [{'id': id, 'family': id, 'weight': None, 'italic': None, 'default': True, 'scripts': ['Latn']} for id in pictured]
        self.train = measured + list(self.pictured.values()); self.position = {f: i for i, f in enumerate(self.train)}
        # Pair distances as the teacher stores them, 16-bit floats, on the device: n² pairs is gigabytes at 32 bits with every
        # collected face in, and a step reads a batch of rows of it. Twins are read off those rows, never held as a matrix.
        n = len(measured); distance = np.full((n, n), np.inf, np.float16)
        # Latin geometry for every face with Latin; faces without Latin use their own script's teacher.
        for script in ['Latn'] + [s for s in self.scripts if s != 'Latn']:
            members, matrix = teacher(script); rows = [self.position.get(int(m), -1) for m in members]; keep = [k for k, r in enumerate(rows) if r >= 0]
            if not keep: continue
            idx = np.array([rows[k] for k in keep]); block = matrix[np.ix_(keep, keep)]
            if script == 'Latn': distance[np.ix_(idx, idx)] = block
            else:
                fresh = np.isinf(distance[idx][:, idx]).all(1)  # rows of faces not yet covered by an earlier script
                for r, ok in zip(idx, fresh):
                    if ok: distance[r, idx] = block[list(idx).index(r)]
        np.fill_diagonal(distance, 0)
        self.distance = torch.from_numpy(distance).to(device); del distance
        self.neighbours, twinned = nearest(self.distance, self.floor)
        self.by_family = {}
        for k, i in enumerate(measured): self.by_family.setdefault(self.faces[i]['family'], []).append(k)
        print('Training faces', n, 'families', len(self.by_family), 'faces with a twin', twinned, 'known by pictures', len(self.pictured), flush=True)

    def role(self, family):
        """A Google family's role from the drawn split; an open family's from the fixed rule (one design in ten held out)."""
        return self.split['families'].get(family) or open_role(family, self.designs.get(family))

    def plan(self, seed, views=2, faces=64, pairs=False, matched=False, marks=0.0):
        """Batches of faces and their nearest designs. Paired views cross case (one lowercase, one capitals or title) and
        often script, so the view loss learns what retrieval needs: one face from different letters. With `matched`, a face
        and its look-alike partner are set in the same letters, size and damage, view by view: what the two share is then
        the text, what a face's own views share is its style, and only style tells them apart. `marks`: the chance that a
        face's second view shows its digits and punctuation instead of letters, when it draws enough of them."""
        rng = random.Random(seed); families = sorted(self.by_family)
        def make():
            anchors = [rng.choice(self.by_family[rng.choice(families)]) for _ in range(faces//2)]
            partners = [int(rng.choice(self.neighbours[a])) for a in anchors]
            pool = lambda k: self.pools[self.faces[self.train[k]]['family']]; own_scripts = lambda k: sorted(set(pool(k)) - {MARKED}); marked = lambda *ks: marks > 0 and all(MARKED in pool(k) for k in ks)
            if matched:
                specs = []
                for a, b in zip(anchors, partners):
                    shared = [s for s in own_scripts(a) if s in own_scripts(b)]
                    pair = draw(a, shared or own_scripts(a), marked(a, b)); specs += pair
                    specs += [(self.train[b], *rest) for _, *rest in pair] if shared else draw(b, own_scripts(b), marked(b))
                return specs
            return [spec for k in anchors + partners for spec in draw(k, own_scripts(k), marked(k))]
        def draw(k, own, marked):
            i = self.train[k]; other = [s for s in own if s != 'Latn'] or own; specs = []
            # CJK fonts nearly always carry Latin too; without this their Hanzi, kana and Hangul would rarely be seen.
            latin = .4 if any(s in own for s in ('Hani', 'Hira', 'Kana', 'Hang')) else .75
            first = 'Latn' if 'Latn' in own and rng.random() < latin else rng.choice(other)
            cases = rng.sample(['lower', rng.choice(['upper', 'title'])], 2) if pairs else [None]*views
            for v in range(views):
                script = first if v == 0 or rng.random() > (.5 if pairs else .3) else rng.choice(own)
                if v and marked and rng.random() < marks: specs.append((i, MARKED, rng.getrandbits(48), rng.random() < .15, None)); continue
                specs.append((i, script, rng.getrandbits(48), rng.random() < .15, cases[v % len(cases)]))
            return specs
        return make


class StoredViews:
    """Stored views of the training families beside the on-the-fly Pillow renders: Chromium renders (development and
    case-diverse data), the browser rasterizer Pillow does not reproduce, labeled with each family's default face; and
    captures: the WhatFontIs development photographs of Google families (train.style_photos), the forum pictures of the
    development threads (train.style_forum) and the web screens of the development sites (train.style_screens), labeled
    with the family's face of the drawn weight and style. The final photographs, the held-out threads and the held-out
    sites are never a source: they stay the reads. `pictures` (train.style_forum pictures): each a request's crop beside a line
    of the font that answered it, for faces known by pictures alone."""
    SOURCES = [('.data/encoder/development.json', '.data/encoder/development.u8', 'chromium'),
               ('.data/encoder/case-training/manifest.json', '.data/encoder/case-training/pixels.u8', 'chromium'),
               ('.data/style/photos-development.json', '.data/style/photos-development.u8', 'photo'),
               ('.data/style/forum-development.json', '.data/style/forum-development.u8', 'photo'),
               ('.data/style/screens-development.json', '.data/style/screens-development.u8', 'screen')]

    def __init__(self, setup, roles=('train',), sources=None):
        default = {f['family']: i for i, f in enumerate(setup.faces) if f['default']}
        styled = {(f['family'], f['weight'], f['italic']): i for i, f in enumerate(setup.faces)}
        self.pixels = []; self.views = []; self.captures = {}; counts = {}
        for manifest_path, pixels_path, renderer in sources or self.SOURCES:
            if not (ROOT/manifest_path).exists(): continue
            manifest = read(ROOT/manifest_path); self.pixels.append(np.memmap(ROOT/pixels_path, dtype=np.uint8, mode='r')); owner = len(self.pixels) - 1
            windows = {}
            for w in manifest['windows']: windows.setdefault(w['source'], []).append((w['offset'], w['width'], w['height']))
            for i, s in enumerate(manifest['samples']):
                # A capture is its own development split: every one counts, in the face of its weight and style when the family has it.
                photo = renderer in ('photo', 'screen')
                face = styled.get((s['family'], s.get('weight'), s.get('italic')), default.get(s['family'])) if photo else default.get(s['family'])
                if s.get('renderer', renderer) == renderer and (photo or s['role'] in roles) and face in setup.position and s['script'] in setup.scripts and i in windows:
                    (self.captures.setdefault(renderer, []) if photo else self.views).append((owner, face, s['script'], windows[i])); counts[renderer] = counts.get(renderer, 0) + 1
        self.requests, self.shown = [], {}
        if setup.pictured:
            manifest, pixels = load_pictures(); self.pixels.append(pixels); owner = len(self.pixels) - 1; windows = {}
            for w in manifest['windows']: windows.setdefault(w['source'], []).append((w['offset'], w['width'], w['height']))
            for i, s in enumerate(manifest['samples']):
                face = setup.pictured.get(s['face'])
                if face is None or i not in windows: continue
                if s['role'] == 'request': self.requests.append((owner, face, s['script'], windows[i]))
                elif s['role'] == 'line': self.shown.setdefault(face, []).append((owner, face, 'Latn', windows[i]))
            counts['requests answered by pictured faces'] = len(self.requests)
        print('Stored training views', ', '.join(f'{n} {r}' for r, n in counts.items()) or 0, flush=True)

    PHOTO_SHARE = .25  # captures are few (tens of thousands against hundreds of thousands of renders): a fixed share of each step's stored views

    def sample(self, rng, count):
        """`count` stored views: a fixed share captures when there are any, split evenly between the kinds of capture there
        are (photographs, screens) so the many screens never crowd out the few photographs, the rest renders."""
        kinds = sorted((k for k in self.captures.values() if k), key=len); total = sum(map(len, kinds))
        captures = min(total, round(count*self.PHOTO_SHARE)); renders = min(len(self.views), count - captures)
        captures = min(total, count - renders); picked = []  # a short list of either kind is filled from the other
        for i, kind in enumerate(kinds):  # the smallest kind first: what it cannot fill goes to the larger ones
            picked += rng.sample(kind, min(len(kind), (captures - len(picked))//(len(kinds) - i)))
        return self.views_of(picked, True) + self.views_of(rng.sample(self.views, renders))

    def views_of(self, entries, capture=False):
        """The entries' windows read from their files; a capture has no clean render for a teacher to read."""
        return [{'face':face,'script':script,'windows':[np.asarray(self.pixels[owner][o:o + w*h]).reshape(h, w) for o, w, h in windows], **({'capture':True} if capture else {})} for owner, face, script, windows in entries]

    def answers(self, rng, count):
        """`count` views, a request's crop and a line of the font that answered it by turns: what a search must bring together."""
        picked = rng.sample(self.requests, min(count//2, len(self.requests)))
        return self.views_of([view for crop in picked for view in (crop, rng.choice(self.shown[crop[1]]))], True)


def losses(e, heads, proxies, setup, views, device, pairs=0.0, follow=None, bank=None, weigh=DISTILL):
    """`follow`: a teacher's unit embedding of each view's clean render, which the view's own embedding then follows, at
    `weigh`; a capture has no clean render, so it follows none: the teacher's reading of a damaged picture is no target.
    `bank`: for the view pairs, the whole batch's unit embeddings taken without gradients ({e, faces, drawn}, and `self`,
    each of these views' own column), so a share's views are compared with every view of the batch at a share's memory."""
    faces = torch.tensor([setup.position[v['face']] for v in views], device=device)
    P = F.normalize(proxies, dim=1); cos = e @ P.T
    rows, near = twin_rows(setup, faces); target = near/near.sum(1, keepdim=True); drawn = torch.tensor([bool(v.get('drawn')) for v in views], device=device)
    # A drawing keeps a font's style but not its exact letterforms: it learns the style neighbourhood (a broad
    # letter-by-letter target), never the identity of one face.
    each = -(target*F.log_softmax(SCALE*(cos - MARGIN*(target > 0)), dim=1)).sum(1)
    identity = each[~drawn].mean() if (~drawn).any() else cos.sum()*0
    valid = torch.isfinite(rows); temperature = torch.where(drawn, DRAWN_T, TEACHER_T)[:, None]
    teacher_p = F.softmax(torch.where(valid, -rows/temperature, torch.full_like(rows, -1e4)), dim=1)
    student = F.log_softmax(torch.where(valid, cos/STUDENT_T, torch.full_like(cos, -1e4)), dim=1)
    geometry = (teacher_p*(torch.log(teacher_p.clamp(min=1e-12)) - student)).sum(1).mean()
    out = heads(e); meta = [setup.faces[v['face']] for v in views]; styled = [k for k, m in enumerate(meta) if m['weight'] is not None]  # a face known by pictures has no weight or slope on record
    weight = F.smooth_l1_loss(out['weight'][styled]/300, torch.tensor([meta[k]['weight'] for k in styled], device=device, dtype=torch.float32)/300) if styled else cos.sum()*0
    italic = F.binary_cross_entropy_with_logits(out['italic'][styled], torch.tensor([float(meta[k]['italic']) for k in styled], device=device)) if styled else cos.sum()*0
    # Scripts too rare for a head class (Lao, Myanmar, N'Ko...) still train identity and style, not the script head.
    labelled = [k for k, v in enumerate(views) if v['script'] in setup.scripts]
    script = F.cross_entropy(out['script'][labelled], torch.tensor([setup.scripts.index(views[k]['script']) for k in labelled], device=device)) if labelled else cos.sum()*0
    known = [k for k, m in enumerate(meta) if m['family'] in setup.category]
    category = F.cross_entropy(out['category'][known], torch.tensor([setup.category[meta[k]['family']] for k in known], device=device)) if known else cos.sum()*0
    tagged = [k for k, m in enumerate(meta) if m['family'] in setup.fine_labels]
    fine = F.binary_cross_entropy_with_logits(out['fine'][tagged], torch.tensor(np.stack([setup.fine_labels[meta[k]['family']] for k in tagged]), device=device)) if tagged else cos.sum()*0
    # View to view, as retrieval compares a query with reference lines: a view's positives are the batch's other views of
    # its face or a twin, every other view (its look-alike partner included) a negative.
    view = cos.sum()*0
    if pairs:
        others, other_faces, other_drawn = (bank['e'], bank['faces'], bank['drawn']) if bank else (e, faces, drawn)
        valid = ~drawn[:, None] & ~other_drawn[None, :]
        valid[torch.arange(len(views), device=device), bank['self'] if bank else torch.arange(len(views), device=device)] = False
        positive = near[:, other_faces] & valid; has = positive.any(1)
        logp = F.log_softmax((e @ others.T/VIEW_T).masked_fill(~valid, -1e4), dim=1)
        if has.any(): view = (-(logp*positive).sum(1)[has]/positive.sum(1)[has]).mean()
    rendered = [k for k, v in enumerate(views) if not v.get('capture') and v['script'] != MARKED]  # a teacher never taught marks says nothing of them
    distill = (1 - (e*follow).sum(1))[rendered].mean() if follow is not None and rendered else cos.sum()*0
    parts = {'identity':identity,'geometry':geometry,'views':view,'distill':distill,'weight':weight,'italic':italic,'script':script,'category':category,'fine':fine}
    total = identity + geometry + pairs*view + weigh*distill + .2*(weight + italic + script + category + fine)
    accuracy = (cos.argmax(1) == faces)[~drawn].float().mean() if (~drawn).any() else cos.sum()*0
    return total, parts, accuracy


def family_levels(names):
    """Each name's level of use, as scripts/popularity.mjs writes it on the shipped faces; 0 for a font hardly met."""
    levels = read(ROOT/'bench/popularity.json')['levels']
    return np.array([levels.get(re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', n).lower()), 0) for n in names], np.float32)


def with_learned(faces, vectors, keys):
    """The references with Google's rows learned from use, each at 49 parts of 50, as src/catalog.mjs readCatalog has them."""
    rows = read(ROOT/'.data/catalogs/learned.json')['catalogs']['google-fonts']; at = {f['id']: i for i, f in enumerate(faces)}
    learned = np.array([r['vector'] for r in rows], np.float32); learned *= .98 / np.linalg.norm(learned, axis=1, keepdims=True)
    return np.concatenate([vectors, learned]), list(keys) + [(at[r['face']], 'learned') for r in rows]


def possible(logits):
    """The scripts a crop may be in, as src/catalog.mjs possible has them: the head's likeliest and every other at a twentieth or more."""
    p = np.exp(logits - logits.max()); p /= p.sum()
    return p >= min(.05, p.max())


def row_votes(rows, learned=False, axis=-1):
    """What a family's rows say together of a crop, by their likenesses to it, the drawn ones past four as the root of how many
    they are: src/catalog.mjs VOTE and weigh."""
    rows = np.asarray(rows, np.float64); learned = np.broadcast_to(learned, rows.shape[axis])
    return (np.exp(40 * (rows - 1)) * np.where(learned, 1, np.sqrt(4 / max(4, (~learned).sum())))).sum(axis)


def with_use(scores, levels, votes):
    """Families by their rows' votes, the most voted at the best score, each one's use added, as src/catalog.mjs matchReadings has
    them: most where the best match is far."""
    best = scores.max(); votes = np.maximum(votes, 1e-300)
    return best + np.log(votes / votes.max()) / 40 + min(1 - best, .1) / 22 * levels


def evaluate(model, heads, setup, roles, device='mps', name='bench', source='pillow', kinds=None, catalog=None, use=False):
    """Frozen benchmark against every face's references (all 2,004 families): identity, twins, style, weight, script.
    `kinds` keeps only those reference lines (Latn-lower, Cyrl…); queries whose family then has none are left out.
    `catalog`: the model's reference vectors and keys already embedded, shared between reads of one checkpoint.
    `use`: rank as the page does, each family's use added (src/catalog.mjs matchReadings) and the rows learned from its use
    beside its own (scripts/learned.mjs); without it, the model alone."""
    bench, bench_pixels = load_bench(name); vectors, keys = catalog or references(model, source, device)
    if use and vectors.shape[1] == 64: vectors, keys = with_learned(setup.faces, vectors, keys)  # the rows are the shipped encoder's; an earlier one has none
    if kinds: keep = [i for i, (_, kind) in enumerate(keys) if kind in kinds]; vectors, keys = vectors[keep], [keys[i] for i in keep]
    faces = setup.faces; family_ids = sorted({faces[f]['family'] for f, _ in keys}); fpos = {f: i for i, f in enumerate(family_ids)}
    owner = np.array([fpos[faces[f]['family']] for f, _ in keys])
    selected = [i for i, q in enumerate(bench['samples']) if q['role'] in roles and q['family'] in fpos]; queries = [bench['samples'][i] for i in selected]
    q = embed_manifest(model, bench, bench_pixels, selected, device); verdict = None
    sims = q @ vectors.T
    sims, keep = fold_readings(queries, sims); queries = [queries[i] for i in keep]; q = q[keep]
    scores = np.full((len(q), len(family_ids)), -2, np.float32); best = np.zeros((len(q), len(family_ids)), np.int64); votes = np.zeros((len(q), len(family_ids)))
    order = np.argsort(owner, kind='stable'); starts = np.r_[0, np.flatnonzero(np.diff(owner[order])) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(order)]):
        cols = order[a:b]; block = sims[:, cols]; best[:, owner[cols[0]]] = cols[block.argmax(1)]; scores[:, owner[cols[0]]] = block.max(1)
        if use: votes[:, owner[cols[0]]] = row_votes(block, np.array([keys[c][1] == 'learned' for c in cols]))
    if heads is not None:
        with torch.no_grad(): verdict = {k: v.cpu().numpy() for k, v in heads(torch.from_numpy(q).to(device)).items()}
    # Twins and style neighbours between default faces, Latin letter-by-letter distance.
    members, matrix = teacher('Latn'); row = {int(m): i for i, m in enumerate(members)}
    default = {f['family']: i for i, f in enumerate(faces) if f['default']}
    fam_rows = np.array([row.get(default[f], -1) for f in family_ids]); have = fam_rows >= 0
    D = np.full((len(family_ids), len(family_ids)), np.inf, np.float32); D[np.ix_(have, have)] = matrix[np.ix_(fam_rows[have], fam_rows[have])]
    rank_of = np.argsort(np.argsort(np.where(np.isfinite(D), D, 9), axis=1, kind='stable'), axis=1)
    scripts = heads.script_labels if heads is not None else setup.scripts  # verdicts decode by the checkpoint's own labels
    supports = np.array([[s in setup.pools.get(f, {}) for f in family_ids] for s in scripts])
    named = {f['family']: f.get('name', '') for f in faces}; levels = family_levels([named[f] for f in family_ids]) if use else None; rows = []
    for n, s in enumerate(queries):
        t = fpos[s['family']]
        for filtered in (False, True) if verdict is not None else (False,):
            sc = scores[n].copy(); drawn = supports[possible(verdict['script'][n])].any(0) if filtered else slice(None)
            if filtered: sc[~drawn] = -3
            if use: ranked = np.full(len(sc), -3.); ranked[drawn] = with_use(sc[drawn], levels[drawn], votes[n][drawn]); sc = ranked
            top = np.argsort(-sc, kind='stable')[:5]
            twin = [(j == t) or (D[t, j] < setup.floor) for j in top]
            face = faces[int(keys[best[n, top[0]]][0])]
            rows.append({'filtered':filtered,'role':s['role'],'script':s['script'],'case':s['case'],'condition':s['condition'],'slice':s.get('slice','main'),'size':s['size'],
                         'long':s['length'] >= 8,'top1':top[0] == t,'top5':t in top,'twin1':twin[0],'twin5':any(twin),
                         'style20':float(np.mean([rank_of[t, j] <= 20 for j in top if j != t])) if np.isfinite(D[t]).sum() > 100 else None,
                         'far':bool(any(rank_of[t, j] > 200 for j in top)) if np.isfinite(D[t]).sum() > 100 else None,
                         'category':float(np.mean([setup.category.get(family_ids[j]) == setup.category.get(s['family']) for j in top])),
                         'scriptOk':float(np.mean([s['script'] in setup.pools.get(family_ids[j], {}) for j in top])),
                         'faceWeightError':abs(face['weight'] - s['weight']) if top[0] == t or twin[0] else None,
                         'faceWeightBias':face['weight'] - s['weight'] if top[0] == t or twin[0] else None,
                         'faceItalic':face['italic'] == s['italic'] if top[0] == t or twin[0] else None,
                         'headWeightError':abs(float(verdict['weight'][n]) - s['weight']) if verdict is not None else None,
                         'headItalic':(verdict['italic'][n] > 0) == s['italic'] if verdict is not None else None,
                         'headScript':scripts[int(verdict['script'][n].argmax())] == s['script'] if verdict is not None else None,
                         'style':CATEGORIES[setup.category[s['family']]] if s['family'] in setup.category else None,
                         'tags':[tag for tag, w in zip(setup.fine, setup.fine_labels.get(s['family'], [])) if w >= .5] + sorted(setup.themes.get(s['family'], ()))})
    def summarize(subset):
        out = {'count': len(subset)}
        for key in ['top1', 'top5', 'twin1', 'twin5', 'style20', 'far', 'category', 'scriptOk', 'faceWeightError', 'faceWeightBias', 'faceItalic', 'headWeightError', 'headItalic', 'headScript']:
            values = [r[key] for r in subset if r[key] is not None]
            if values: out[key] = float(np.mean(values))
        return out
    report = {}
    for filtered in (False, True) if verdict is not None else (False,):
        base = [r for r in rows if r['filtered'] == filtered]; name = 'scriptFiltered' if filtered else 'unfiltered'
        groups = {'all': base}
        for key in ['role', 'script', 'case', 'condition', 'slice', 'long', 'size', 'style']:
            for value in sorted({str(r[key]) for r in base}): groups[f'{key}/{value}'] = [r for r in base if str(r[key]) == value]
        for tag in setup.fine + sorted(set().union(*setup.themes.values())): groups['tag' + tag] = [r for r in base if tag in r['tags']]
        for role in sorted({r['role'] for r in base}):
            groups[f'{role}/latin-clean-5to10'] = [r for r in base if r['role'] == role and r['script'] == 'Latn' and r['condition'] == 'clean']
        report[name] = {k: summarize(v) for k, v in groups.items() if v}
    return report


def fold_readings(samples, sims):
    """A picture packed as several readings (train.style_photos: as it stands, cleaned, turned) is one query, each reference
    at its likeness to the nearest reading, as the page reads a crop. Its principal reading, the first line cleaned when it
    was, else as it stands, keeps the row and speaks for it to the heads. Returns the folded likenesses and the
    kept sample indices in order; a sample with no picture stands alone."""
    groups = {}
    for i, s in enumerate(samples): groups.setdefault(s.get('picture', ('alone', i)), []).append(i)
    if len(groups) == len(samples): return sims, list(range(len(samples)))
    lead = lambda members: next((i for i in members if samples[i].get('reading') == 'cleaned' and samples[i].get('line', 0) == 0), members[0])
    return np.stack([sims[members].max(0) for members in groups.values()]), [lead(members) for members in groups.values()]


def carried(state, setup):
    """A checkpoint's proxies placed by face id among this setup's training faces: the rows, and which faces have one. A
    checkpoint from before the ids were kept holds the measured faces in order, when it has as many."""
    ids = [setup.faces[f]['id'] for f in setup.train]; held = state.get('faces') or (ids[:len(setup.distance)] if len(state['proxies']) == len(setup.distance) else [])
    row = {id: k for k, id in enumerate(held)}; have = np.array([id in row for id in ids]); out = np.zeros((len(ids), state['proxies'].shape[1]), np.float32)
    out[have] = state['proxies'].numpy()[[row[id] for id in ids if id in row]]
    return out, have


def twin_families(setup, families):
    """Whether each pair of families holds one design: their default faces nearer than the renderer's noise, by Latin letters."""
    members, matrix = teacher('Latn'); row = {int(m): i for i, m in enumerate(members)}
    default = {f['family']: i for i, f in enumerate(setup.faces) if f['default']}; at = np.array([row.get(default[f], -1) for f in families]); have = np.flatnonzero(at >= 0)
    near = np.eye(len(families), dtype=bool); near[np.ix_(have, have)] |= matrix[np.ix_(at[have], at[have])] < setup.floor
    return near


LETTERS = {'Latn-lower', 'Latn-upper'}
# What is asked, of which benchmark's queries, among which references: capitals for lowercase, Latin for every other script,
# and Latin letters for lines of digits or punctuation alone (train.style_marks).
CROSS = {'lowercaseFromCapitals': ('catalog', 'lower', {'Latn-upper'}), 'otherScriptsFromLatin': ('catalog', 'native', LETTERS),
         'digitsFromLetters': ('marks', 'digits', LETTERS), 'marksFromLetters': ('marks', 'marks', LETTERS)}


def cross_read(model, setup, catalog, device='mps', roles=('validation',)):
    """Style across letters: queries in one case or script searched among references in another only, top five with
    identical designs credited, no script filter. The catalog holds every case and script, so nothing else shows whether
    the model reads a face's style or its letters."""
    benches = {name: load_bench(name) for name, _, _ in CROSS.values()}; vectors, keys = catalog; out = {}
    for label, (name, case, kinds) in CROSS.items():
        bench, pixels = benches[name]
        rows = [i for i, (_, kind) in enumerate(keys) if kind in kinds]; families = sorted({setup.faces[keys[i][0]]['family'] for i in rows}); at = {f: i for i, f in enumerate(families)}
        owner = torch.tensor([at[setup.faces[keys[i][0]]['family']] for i in rows], device=device); V = torch.from_numpy(vectors[rows]).to(device)
        picked = [i for i, s in enumerate(bench['samples']) if s['role'] in roles and s['case'] == case and s['family'] in at]
        q = torch.from_numpy(embed_manifest(model, bench, pixels, picked, device)).to(device); twins = twin_families(setup, families); hits = 0
        for start in range(0, len(q), 256):
            sims = q[start:start + 256] @ V.T; best = torch.full((len(sims), len(families)), -2.0, device=device).scatter_reduce(1, owner.expand(len(sims), -1), sims, 'amax')
            for n, top in enumerate(best.topk(5, dim=1).indices.cpu().numpy()): hits += bool(twins[at[bench['samples'][picked[start + n]]['family']], top].any())
        out[label] = {'count': len(picked), 'twin5': hits/max(1, len(picked))}
    return out


def requests_read(model, device='mps'):
    """The forum's validation requests answered by DaFont faces, searched among the gallery of DaFont's own previews
    (train.style_forum pictures): top one and top five, apart for faces that are classes of a pictured run and faces that
    never are. These threads train nothing."""
    manifest, pixels = load_pictures(); samples = manifest['samples']; shown = [i for i, s in enumerate(samples) if s.get('gallery')]; asked = [i for i, s in enumerate(samples) if s['role'] == 'validation']
    V = torch.from_numpy(embed_manifest(model, manifest, pixels, shown, device)).to(device); q = torch.from_numpy(embed_manifest(model, manifest, pixels, asked, device)).to(device)
    top = torch.cat([(q[k:k + 256] @ V.T).topk(5, dim=1).indices for k in range(0, len(q), 256)]).cpu().numpy(); classes = set(manifest['faces']); out = {'gallery': len(shown)}
    right = np.array([[samples[shown[j]]['face'] == samples[i]['face'] for j in row] for i, row in zip(asked, top)]); seen = np.array([samples[i]['face'] in classes for i in asked])
    for label, mask in (('all', np.ones(len(asked), bool)), ('seen', seen), ('unseen', ~seen)): out[label] = {'count': int(mask.sum()), 'top1': float(right[mask, 0].mean()) if mask.any() else None, 'top5': float(right[mask].any(1).mean()) if mask.any() else None}
    return out


def balance(reads, floor):
    """What a pictured run selects on: people's requests for one half, the cross reads together for the other, once its
    catalog read keeps within half a point of where it began; below that floor, no check beats one above it."""
    return float((reads['requests']['all']['top5'] + np.mean([c['twin5'] for c in reads['cross'].values()]))/2) - (1 if reads['catalog'] < floor - .005 else 0)


def run_seed(run, seed=None):
    """A run's data seed: given, or derived from its name, so a continuation never replays its parent's batches."""
    return zlib.crc32(run.encode()) if seed is None else seed


def train(run, roles, steps, warm, workers, check=2500, architecture=CORPUS_ARCH, lr=2e-4, drawn=0.0, pairs=0.0, seed=None, select='bench:development', photo=0.0, teacher=None, dimensions=DIMENSIONS, cluster=0, confused=False, clean=0.0, arc=0.0, answers=0, matched=False, distill=DISTILL, marks=0.0, cut=PARTS):
    """With `teacher` (a run), a student of `architecture` learns that run's embedding of each view's clean render while
    seeing the damaged or photographed one, starting from the teacher's heads and proxies. Without `warm` or a teacher the
    run starts from scratch at `dimensions`: the control that says whether the teacher was needed. With `cluster` (bits),
    the warm model is folded and its weights clustered (train.ten_model.clustered); the codebooks, scales, biases and heads
    train, the indices stay, and the checkpoint keeps the clusters for an exact export.
    `select` names the benchmark and role that pick checkpoints: the frozen benchmark's development families, or the
    catalog benchmark's validation set (fresh text for every family) when the whole catalog trains. `none` saves the end.
    `answers`: views a step takes from forum requests and the DaFont previews that answered them, their faces classes of
    their own (train.style_pictures); `reads` then selects on requests and cross-letter reads, the catalog read a floor
    (balance). `matched`: look-alikes set in the same letters, `marks`: the chance of a view of digits and punctuation
    (Setup.plan). Every check is kept as step-N.pt."""
    balanced = select == 'reads'
    bench_name, select_role = ('catalog', 'validation') if balanced else select.split(':') if select != 'none' else (None, None)
    if (bench_name, select_role) == ('bench', 'development') and 'development' in roles: raise ValueError('Development families train here: select on catalog:validation')
    seed = run_seed(run, seed); device = 'mps'; torch.manual_seed(seed); out = ROOT/'.data/style'/run; out.mkdir(parents=True, exist_ok=True)
    if (out/'progress.json').exists(): raise ValueError('Existing style run: ' + run)
    bound(DEVICE_GB)
    setup = Setup(roles, device, load_pictures()[0]['faces'] if answers else ())
    if marks:
        for family, chars in mark_pools().items():
            if setup.pools.get(family): setup.pools[family][MARKED] = chars
    teacher_model = teacher_state = None
    if teacher: teacher_model, _, teacher_state = load_run(teacher, device); teacher_model.eval()
    if warm:
        start_state = torch.load(warm, map_location='cpu', weights_only=False); source = architecture_of(start_state)
        dimensions = dimensions_of(start_state); model = Classifier(dimensions, architecture=source, dilations=[1, 1, 2, 2, 1]); model.load_state_dict(start_state['state'])
        # A wider run starts from the narrower model's exact function: duplicated channels, divided weights, a little noise.
        model = (model if source == architecture else widen(model, noise=1e-4, architecture=architecture)).to(device)
    elif teacher_state: start_state = {k: v for k, v in teacher_state.items() if k != 'state'}; dimensions = dimensions_of(teacher_state); model = Classifier(dimensions, architecture=architecture, dilations=[1, 1, 2, 2, 1]).to(device)
    else: start_state = {}; model = Classifier(dimensions, architecture=architecture, dilations=[1, 1, 2, 2, 1]).to(device)  # from scratch: the control for a student
    if cluster: model = clustered(model, cluster).to(device)
    heads = Heads(setup.scripts, setup.fine, dimensions).to(device)
    if 'heads' in start_state: heads.load_state_dict(adapt_heads(start_state, setup.scripts, setup.fine, heads.state_dict()))  # continuing a style run
    init, have = carried(start_state, setup) if 'proxies' in start_state and start_state['proxies'].shape[1] == dimensions else (np.zeros((len(setup.train), dimensions), np.float32), np.zeros(len(setup.train), bool))
    if not have.all():
        # Imprint the other faces' proxies from their references, so identity starts from the warm embedding: catalog
        # lines for a face with files, DaFont's own preview lines for a face known by pictures.
        fresh = np.random.default_rng(seed).normal(0, .01, init.shape).astype(np.float32); measured = len(setup.distance)
        if not have[:measured].all():
            refs, ref_pixels = load_references(); vectors, keys = reference_vectors(lambda m, p, s: embed_manifest(model, m, p, s, device), refs, ref_pixels)
            for (f, _), v in zip(keys, vectors):
                if f in setup.position: fresh[setup.position[f]] += v
        if setup.pictured and not have[measured:].all():
            manifest, pixels = load_pictures(); lines = [i for i, s in enumerate(manifest['samples']) if s['role'] == 'line']
            for i, v in zip(lines, embed_manifest(model, manifest, pixels, lines, device)): fresh[setup.position[setup.pictured[manifest['samples'][i]['face']]]] += v
        init[~have] = fresh[~have]
    print(f'Proxies: {int(have.sum())} carried by face id, {int((~have).sum())} imprinted', flush=True)
    proxies = nn.Parameter(torch.from_numpy(np.array(init, np.float32)).to(device))
    optimizer = torch.optim.AdamW([{'params':model.parameters(),'lr':lr,'weight_decay':1e-4},
                                   {'params':[proxies],'lr':2e-3,'weight_decay':0},{'params':heads.parameters(),'lr':2e-3,'weight_decay':1e-4}])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1)/500)*(.05 + .95*.5*(1 + np.cos(np.pi*min(s, steps)/steps))))
    # With `confused`, each face's partners are its teacher neighbours and, as many again, the faces the model's own proxies
    # put nearest it, refreshed at every check: hard negatives from the model's current confusions.
    teacher_neighbours = setup.neighbours
    def refresh():
        if confused: setup.neighbours = np.concatenate([teacher_neighbours, confusions(proxies, setup, teacher_neighbours.shape[1])], 1)
    refresh()
    stream = Stream(setup.faces, setup.pools, setup.plan(seed, pairs=pairs > 0, matched=matched, marks=marks), workers=workers, drawn=drawn, photo=photo, teacher=teacher is not None, clean=clean, arc=arc)
    stored = StoredViews(setup, ('train',) if roles == ['train'] else ('train', 'validation', 'reference', 'test')); mix = random.Random(seed + 1)
    pins = {p: sha(ROOT/p) for p in ['train/style.py', 'train/style_data.py', 'train/style_teacher.py', 'train/style_catalog.py', 'train/style_pictures.py', 'train/ten_model.py', 'bench/corpus.json', 'bench/encoder-split.json']}
    history = []; best = -2; start = time.perf_counter(); running = {}
    def checkpoint(step):
        nonlocal best
        # Each read embeds the three-size references; its buffers leave the MPS cache before the next, or training swaps.
        catalog = references(model, 'browser', device); torch.mps.empty_cache()  # the shipped Chromium references, embedded once for every read below
        report = evaluate(model, heads, setup, [select_role], name=bench_name, source='browser', catalog=catalog)
        dev = report['scriptFiltered']['all']; value = dev['twin5']; drawn_result = None
        if drawn:  # a run that learns drawings selects on drawings too: their top-5 category agreement, development queries only
            drawn_result = evaluate(model, heads, setup, ['development'], name='bench-sketch', source='browser', catalog=catalog)['scriptFiltered']['all']; value = (value + drawn_result['category'])/2
        # Photographs (train.style_photos), when packed: tracked at every check, never selected on.
        photos = evaluate(model, heads, setup, ['development'], name='photos-development', source='browser', catalog=catalog)['scriptFiltered']['all'] if (STYLE/'photos-development.json').exists() else None
        reads = None
        if balanced or answers:
            reads = {'catalog': dev['twin5'], 'requests': requests_read(model, device), 'cross': cross_read(model, setup, catalog, device)}
            if balanced: value = balance(reads, history[0]['reads']['catalog'] if history else dev['twin5'])
        torch.mps.empty_cache()
        history.append({'step':step,'selection':value,'development':report['scriptFiltered']['all'],'unfiltered':report['unfiltered']['all'],'sketch':drawn_result,'photos':photos,'reads':reads,'seconds':time.perf_counter() - start})
        # Every check is kept: a later read may prefer one the selection passed over.
        torch.save({'state':plain_state(model) if cluster else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},'heads':{k: v.detach().cpu().clone() for k, v in heads.state_dict().items()},
                    'proxies':proxies.detach().cpu().clone(),'faces':[setup.faces[f]['id'] for f in setup.train],'step':step,'pins':pins,'scripts':setup.scripts,'fine':setup.fine,'architecture':architecture, **({'clusters': clusters_of(model)} if cluster else {})}, out/f'step-{step}.pt')
        if value > best: best = value; shutil.copyfile(out/f'step-{step}.pt', out/'best.pt')
        save(out/'progress.json', {'run':run,'roles':roles,'steps':steps,'warm':str(warm),'teacher':teacher,'cluster':cluster,'lr':lr,'pairs':pairs,'answers':answers,'matched':matched,'distill':distill,'marks':marks,'cut':cut,'photo':photo,'clean':clean,'arc':arc,'confused':confused,'seed':seed,'architecture':architecture,'select':select,'pins':pins,'history':history,'best':best})
        print(f'check {step}: {select_role} twin-top5 {dev["twin5"]:.4f} top1 {dev["twin1"]:.4f} style20 {dev.get("style20", 0):.3f} far {dev.get("far", 0):.3f} '
              f'weightErr {dev.get("headWeightError", 0):.0f} italic {dev.get("headItalic", 0):.3f} script {dev.get("headScript", 0):.3f}' + (f' sketch twin-top5 {drawn_result["twin5"]:.4f} category {drawn_result["category"]:.4f} selection {value:.4f}' if drawn_result else '') + (f' photos twin-top5 {photos["twin5"]:.4f} top1 {photos["twin1"]:.4f}' if photos else '')
              + (f' requests top5 {reads["requests"]["all"]["top5"]:.4f} unseen {reads["requests"]["unseen"]["top5"]:.4f} ' + ' '.join(f'{k} {v["twin5"]:.4f}' for k, v in reads['cross'].items()) + f' selection {value:.4f}' if reads else '') + f' ({time.perf_counter() - start:.0f}s, {torch.mps.driver_allocated_memory()/1e9:.1f} GB on the device)', flush=True)
    try:
        if select_role: checkpoint(0)
        for step in range(1, steps + 1):
            views = next(stream) + stored.sample(mix, 32) + stored.answers(mix, answers); mix.shuffle(views); model.train(); heads.train()
            optimizer.zero_grad(set_to_none=True)
            # A step's activations with gradients are most of the device's memory. Every loss but the view pairs is a mean over
            # views, so the shuffled batch is taken in `cut` interleaved shares whose gradients add up to the whole batch's.
            # Batch statistics are then each share's own (hundreds of windows, shuffled so the shares are alike). The view
            # pairs couple the batch's views: the whole batch is first embedded without gradients as the bank each share's
            # views are compared with, so the working set stays a share's (taken whole, a wide batch ran the device out of memory).
            shares = [views[k::cut] for k in range(cut)]; bank = None
            if pairs:
                with torch.no_grad(): bank = {'e': torch.cat([embed_views(model, *tensors(s, device), len(s)) for s in shares])}
                bank.update(faces=torch.tensor([setup.position[v['face']] for s in shares for v in s], device=device), drawn=torch.tensor([bool(v.get('drawn')) for s in shares for v in s], device=device))
                starts = np.cumsum([0] + [len(s) for s in shares])
            for k, part in enumerate(shares):
                pixels, sizes, owners = tensors(part, device)
                e = embed_views(model, pixels, sizes, owners, len(part)); follow = None
                if teacher_model:  # the teacher reads each view's clean render; stored Chromium views have only themselves
                    with torch.no_grad(): follow = embed_views(teacher_model, *tensors([{**v, 'windows': v.get('clean', v['windows'])} for v in part], device), len(part))
                total, parts, accuracy = losses(e, heads, proxies, setup, part, device, pairs, follow, {**bank, 'self': torch.arange(int(starts[k]), int(starts[k + 1]), device=device)} if bank else None, distill)
                share = len(part)/len(views); (total*share).backward()
                for k, v in [*parts.items(), ('accuracy', accuracy)]: running[k] = running.get(k, 0) + v.detach()*share
                del pixels, e, follow, total, parts
            del bank
            torch.nn.utils.clip_grad_norm_([*model.parameters(), proxies, *heads.parameters()], 5); optimizer.step(); schedule.step()
            # Batches differ in their number of windows, and the allocator keeps a block of every size it has met: released
            # every few steps, the device holds a step's working set instead of growing to the cap.
            if step % 25 == 0: torch.mps.empty_cache()
            if step % REPORT == 0:  # one device sync per report, not per step
                print(f'step {step}: ' + ' '.join(f'{k} {float(v)/REPORT:.3f}' for k, v in running.items()) + f' ({time.perf_counter() - start:.0f}s, {torch.mps.driver_allocated_memory()/2**30:.1f} GB on the device)', flush=True); running = {}
            if step % check == 0:
                if select_role: checkpoint(step)
                refresh()
        if not select_role:
            torch.save({'state':{k: v.detach().cpu().clone() for k, v in model.state_dict().items()},'heads':{k: v.detach().cpu().clone() for k, v in heads.state_dict().items()},
                        'proxies':proxies.detach().cpu().clone(),'faces':[setup.faces[f]['id'] for f in setup.train],'step':steps,'pins':pins,'scripts':setup.scripts,'fine':setup.fine,'architecture':architecture}, out/'best.pt')
            save(out/'progress.json', {'run':run,'roles':roles,'steps':steps,'warm':str(warm),'pins':pins,'history':[],'best':None})
    finally:
        stream.close()


def samples(model, heads, setup, device='mps', source='pillow', catalog=None):
    """The eight reported demo samples ("Quiet rivers flow", 56 px, full resolution): rank and top five under the
    per-face catalog with the script filter, exactly as the demo searches."""
    from train.encoder_quality import OUT as QUALITY
    vectors, keys = catalog or references(model, source, device)
    faces = setup.faces; families = sorted({faces[f]['family'] for f, _ in keys}); fpos = {f: i for i, f in enumerate(families)}
    owner = np.array([fpos[faces[f]['family']] for f, _ in keys]); result = []
    for case in read(QUALITY/'demo-before.json'):
        chunks = []; windows = []; offset = 0
        for w in case['inputs']:
            raw = np.round(np.array(w['pixels'])*255).astype(np.uint8); windows.append({'source':0,'offset':offset,'width':w['width'],'height':w['height']}); chunks.append(raw); offset += len(raw)
        q = embed_manifest(model, {'windows': windows}, np.concatenate(chunks), [0], device)
        allowed = np.ones(len(families), bool)
        if heads is not None:
            with torch.no_grad(): script = heads.script_labels[int(heads(torch.from_numpy(q).to(device))['script'][0].argmax())]
            covered = np.array([script in setup.pools.get(f, {}) for f in families])
            if covered.any(): allowed = covered
        sims = (q @ vectors.T)[0]; scores = np.full(len(families), -2.0)
        for j in range(len(families)): scores[j] = sims[owner == j].max() if allowed[j] else -2
        order = np.argsort(-scores, kind='stable'); family = case['source']['known'].replace('-', '')
        result.append({'family':family,'rank':int(np.flatnonzero(np.array(families)[order] == family)[0] + 1),'top5':[families[j] for j in order[:5]]})
    return result


def load_run(run, device='mps', exported=False):
    """A run's best checkpoint, or with `exported` the encoder as shipped (encoder.json: folded, weights rounded as the
    page reads them), so reported accuracy is the page's."""
    state = torch.load(ROOT/'.data/style'/run/'best.pt', map_location='cpu', weights_only=False)
    if exported:
        from train.encoder import load_encoder
        model = load_encoder(ROOT/'.data/style'/run/'encoder.json')
    else: model = Classifier(dimensions_of(state), training='clusters' not in state, architecture=architecture_of(state), dilations=[1, 1, 2, 2, 1]); model.load_state_dict(state['state'])  # a clustered run's state is folded
    heads = Heads(state['scripts'], state['fine'], dimensions_of(state)); heads.load_state_dict(state['heads'])
    return model.to(device).eval(), heads.to(device).eval(), state


def fold_head(state, basis):
    """The checkpoint's head folded onto `basis` (k × dimensions, orthonormal rows): a window's output becomes basis · e,
    whose unit vector is the direction of unit(basis · unit(e)), so the same catalog rule applies in k numbers."""
    P = torch.as_tensor(basis, dtype=torch.float32); folded = dict(state)
    folded['head.weight'] = P @ state['head.weight']; folded['head.bias'] = P @ state['head.bias']
    return folded


def project(run, dimensions=64):
    """A run cut to `dimensions` numbers: the leading principal directions of its unit reference-line embeddings (all
    faces, cases, scripts and sizes) become the head, and the typed heads are refit on the projected lines, labelled by
    their faces. Saved as run `<run>-<dimensions>`, which exports and measures like any other."""
    if dimensions % 16 or not 16 <= dimensions < DIMENSIONS: raise ValueError('Dimensions: a multiple of 16 below the encoder width')
    model, heads, state = load_run(run); setup = Setup(['train']); refs, ref_pixels = load_references('references-browser')
    lines = embed_manifest(model, refs, ref_pixels, list(range(len(refs['samples']))), 'mps')  # unit, one per line
    values, vectors = np.linalg.eigh(lines.T.astype(np.float64) @ lines); order = np.argsort(values)[::-1]
    basis = vectors[:, order[:dimensions]].T.astype(np.float32); explained = float(values[order[:dimensions]].sum()/values.sum())
    projected = torch.from_numpy(lines @ basis.T).to('mps'); projected = F.normalize(projected, dim=1)
    # Heads: the old ones seen through the basis start the fit, since e ≈ basisᵀ(basis · e).
    faces = setup.faces; fitted = Heads(state['scripts'], state['fine'], dimensions).to('mps'); P = torch.from_numpy(basis).to('mps')
    with torch.no_grad():
        for name in ['weight', 'italic', 'script', 'category', 'fine']:
            layer = getattr(heads, name); target = getattr(fitted, name); target.weight.copy_(layer.weight @ P.T); target.bias.copy_(layer.bias)
    samples = refs['samples']; face_of = torch.tensor([s['face'] for s in samples], device='mps')
    weight = torch.tensor([faces[s['face']]['weight'] for s in samples], device='mps', dtype=torch.float32)
    italic = torch.tensor([float(faces[s['face']]['italic']) for s in samples], device='mps')
    script = torch.tensor([state['scripts'].index(s['kind'].split('-')[0]) if s['kind'].split('-')[0] in state['scripts'] else -1 for s in samples], device='mps')
    category = torch.tensor([setup.category.get(faces[s['face']]['family'], -1) for s in samples], device='mps')
    tagged = torch.tensor([faces[s['face']]['family'] in setup.fine_labels for s in samples], device='mps')
    fine = torch.tensor(np.stack([setup.fine_labels.get(faces[s['face']]['family'], np.zeros(len(state['fine']), np.float32)) for s in samples]), device='mps')
    optimizer = torch.optim.Adam(fitted.parameters(), lr=1e-3); g = torch.Generator(device='cpu').manual_seed(run_seed(run))
    for epoch in range(10):
        for start in range(0, len(samples), 4096):
            idx = torch.randperm(len(samples), generator=g)[start:start + 4096].to('mps'); out = fitted(projected[idx])
            loss = F.smooth_l1_loss(out['weight']/300, weight[idx]/300) + F.binary_cross_entropy_with_logits(out['italic'], italic[idx])
            known = script[idx] >= 0; loss = loss + (F.cross_entropy(out['script'][known], script[idx][known]) if known.any() else 0)
            known = category[idx] >= 0; loss = loss + (F.cross_entropy(out['category'][known], category[idx][known]) if known.any() else 0)
            known = tagged[idx]; loss = loss + (F.binary_cross_entropy_with_logits(out['fine'][known], fine[idx][known]) if known.any() else 0)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        out = fitted(projected); verdicts = {'italic': float(((out['italic'] > 0) == (italic > .5)).float().mean()),
            'script': float((out['script'].argmax(1) == script)[script >= 0].float().mean()), 'weightError': float((out['weight'] - weight).abs().mean())}
    target = ROOT/'.data/style'/f'{run}-{dimensions}'; target.mkdir(parents=True, exist_ok=True)
    proxies = {'proxies': F.normalize(state['proxies'] @ torch.from_numpy(basis).T, dim=1)} if 'proxies' in state else {}
    torch.save({**state, 'state': fold_head(state['state'], basis), 'heads': {k: v.cpu() for k, v in fitted.state_dict().items()}, **proxies,
                'projection': {'from': run, 'dimensions': dimensions, 'explained': explained, 'lines': len(samples), 'heads': verdicts}}, target/'best.pt')
    progress = read(ROOT/'.data/style'/run/'progress.json'); save(target/'progress.json', {**progress, 'run': f'{run}-{dimensions}', 'projection': {'from': run, 'dimensions': dimensions, 'explained': explained, 'heads': verdicts}})
    print(f'Projected {run} to {dimensions} numbers: {100*explained:.2f}% of the reference variance; heads on the lines: italic {100*verdicts["italic"]:.1f}% script {100*verdicts["script"]:.1f}% weight error {verdicts["weightError"]:.0f}', flush=True)
    return target


def threshold_of(present, absent):
    """The score below which a match is called unknown: the cut that best separates present queries (their font in the
    catalog) from absent ones, by Youden's J = coverage of present + rejection of absent - 1, over the scores seen."""
    present = np.sort(np.asarray(present, np.float64)); absent = np.sort(np.asarray(absent, np.float64))
    cuts = np.unique(np.concatenate([present, absent])); best = None
    for cut in cuts:
        coverage = float((present >= cut).mean()); accepted = float((absent >= cut).mean()); j = coverage - accepted
        if best is None or j > best[0]: best = (j, float(cut), coverage, accepted)
    return {'threshold': best[1], 'presentCoverage': best[2], 'absentAcceptance': best[3]}


def top_scores(model, heads, setup, name, roles, catalog, device='mps'):
    """Each query's best family score under the page's search: the scripts the heads say it may be in filter faces that draw
    none of them, families score by their best face. Returns the scores and, for present queries, whether the family was found."""
    bench, pixels = load_bench(name); vectors, keys = catalog
    faces = setup.faces; family_ids = sorted({faces[f]['family'] for f, _ in keys}); fpos = {f: i for i, f in enumerate(family_ids)}
    owner = np.array([fpos[faces[f]['family']] for f, _ in keys])
    selected = [i for i, q in enumerate(bench['samples']) if q['role'] in roles]; queries = [bench['samples'][i] for i in selected]
    q = embed_manifest(model, bench, pixels, selected, device)
    with torch.no_grad(): script = heads(torch.from_numpy(q).to(device))['script'].cpu().numpy()
    supports = np.array([[s in setup.pools.get(f, {}) for f in family_ids] for s in heads.script_labels])
    sims = q @ vectors.T; scores = np.full((len(q), len(family_ids)), -2, np.float32)
    order = np.argsort(owner, kind='stable'); starts = np.r_[0, np.flatnonzero(np.diff(owner[order])) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(order)]): cols = order[a:b]; scores[:, owner[cols[0]]] = sims[:, cols].max(1)
    for n in range(len(q)): scores[n][~supports[possible(script[n])].any(0)] = -3
    top = scores.max(1); found = np.array([bool(s.get('family')) and fpos.get(s['family']) is not None and fpos[s['family']] in np.argsort(-scores[n], kind='stable')[:5] for n, s in enumerate(queries)])
    return top, found


def calibrate_rejection(model, heads, setup, device='mps'):
    """The shipped rejection block: a threshold from photographs of fonts the catalog holds (photos-development) against
    photographs of fonts no catalog holds (photos-absent), with what it keeps and what it lets through."""
    catalog = references(model, 'browser', device); torch.mps.empty_cache()
    present, found = top_scores(model, heads, setup, 'photos-development', ['development'], catalog, device)
    absent, _ = top_scores(model, heads, setup, 'photos-absent', ['absent'], catalog, device)
    clean, _ = top_scores(model, heads, setup, 'catalog', ['validation'], catalog, device)
    rule = threshold_of(present, absent); cut = rule['threshold']
    # A rule that turns away most present photographs to catch absent ones is worse than none: it stays out of the file.
    rule['separation'] = rule['presentCoverage'] - rule['absentAcceptance']; rule['shipped'] = rule['separation'] >= REJECTION_FLOOR
    return {**rule, 'acceptedPresentTop5': float(found[present >= cut].mean()) if (present >= cut).any() else None, 'renderCoverage': float((clean >= cut).mean()),
            'present': len(present), 'absent': len(absent), 'renders': len(clean),
            'curve': [{'threshold': float(c), 'presentCoverage': float((present >= c).mean()), 'absentAcceptance': float((absent >= c).mean()), 'renderCoverage': float((clean >= c).mean())}
                      for c in np.round(np.arange(.5, .96, .05), 2)],
            'scope': 'WhatFontIs-Bench photographs: development pictures of catalog families against pictures of fonts in no shipped catalog; renders are catalog validation.'}


def shipped_preparation():
    """The window geometry the encoder was trained for, from the shipped encoder, with the hashes of the preparation
    files as they are now: the site build refuses a model whose block names other files than the ones that run."""
    geometry = {k: v for k, v in read(ROOT/'models/encoder/encoder.json')['preparation'].items() if k not in ('sha256', 'normalizerSha256', 'lineSha256')}
    return {**geometry, 'sha256': sha(ROOT/'src/input.mjs'), 'normalizerSha256': sha(ROOT/'src/prepare.mjs'), 'lineSha256': sha(ROOT/'src/line.mjs')}


HEAD_DECIMALS = 4  # past four places a head's logit moves under 0.0004 and a predicted weight under 0.12 units (64 numbers of unit length)


def head_layer(weight, bias, decimals=HEAD_DECIMALS):
    """A head's layer as JSON numbers. Rounded as doubles: a rounded float32 prints every digit of its nearest double,
    seventeen where four were meant."""
    numbers = lambda values: np.round(np.asarray(values, np.float64), decimals).tolist()
    return {'weights': numbers(weight), 'bias': numbers(bias)}


def export_run(run):
    """Encoder with 6-bit weights (bench/style.md, Quantization); the typed heads travel in the same file as small float layers."""
    model, heads, state = load_run(run, 'cpu')
    dimensions = model.head.out_features
    if 'clusters' in state:  # clustered weights export from their codebooks, scales and indices, exactly as trained
        biases = [state['state'][f'{name}.bias'] for name in [*(f'convs.{i}' for i in range(len(model.convs))), 'head']]
        artifact, _ = export_clusters(state['clusters'], biases, model.architecture, model.dilations, [str(i) for i in range(dimensions)], shipped_preparation())
    else: artifact, _ = export(model.train(), [str(i) for i in range(dimensions)], shipped_preparation(), bits=6)
    del artifact['fonts']; artifact.update(kind='font-encoder', dimensions=dimensions, normalization='l2')
    layers = {k: v.numpy() for k, v in state['heads'].items()}
    layer = lambda name: head_layer(layers[name + '.weight'], layers[name + '.bias'])
    artifact['heads'] = {'weight': {**layer('weight'), 'scale': 300, 'offset': 400}, 'italic': layer('italic'),
                         'script': {**layer('script'), 'labels': state['scripts']}, 'category': {**layer('category'), 'labels': CATEGORIES},
                         'fine': {**layer('fine'), 'labels': state['fine']}}
    # Rejection, calibrated on the exported weights, ships in the same file when the photograph sets are packed.
    if (STYLE/'photos-absent.json').exists() and (STYLE/'photos-development.json').exists():
        from train.encoder import load_encoder
        setup = Setup(['train']); exported = load_export({**artifact, 'fonts': [str(i) for i in range(dimensions)]}).to('mps')
        rejection = calibrate_rejection(exported, heads.to('mps'), setup)
        print(f"Rejection: unknown below {rejection['threshold']:.3f} would keep {100*rejection['presentCoverage']:.1f}% of present photos, let through {100*rejection['absentAcceptance']:.1f}% of absent ones, keep {100*rejection['renderCoverage']:.1f}% of clean renders: "
              + ('shipped' if rejection['shipped'] else f"not shipped, separation {rejection['separation']:.2f} below {REJECTION_FLOOR}"), flush=True)
        if rejection['shipped']: artifact['rejection'] = rejection
        save(ROOT/'.data/style'/run/'rejection.json', rejection)  # the curve stays beside the run either way
    save(ROOT/'.data/style'/run/'encoder.json', artifact); print('Exported', run, sha(ROOT/'.data/style'/run/'encoder.json'), flush=True)


def family_twins():
    """Per default face of every family the teacher spans, Google's and the open ones, the families whose letters in each
    script are closer than the noise floor: {family id: {script: [family ids, nearest first]}}. Twins cross catalogs, so a
    clone in another catalog (Liberation Sans for Arimo) counts as the same design on the page and in the reads. Computed
    once a process and written to .data/style/twins.json, which scripts/catalog-files.mjs reads for the file-built catalogs."""
    if not hasattr(family_twins, 'cache'):
        faces = read(STYLE/'faces.json')['faces']; noise = read(STYLE/'noise-floor.json')['p95']; out = {}
        for path in sorted(STYLE.glob('teacher-*.npz')):
            script = path.stem.split('-', 1)[1]; members, matrix = teacher(script); row = {int(m): i for i, m in enumerate(members)}
            defaults = [i for i, f in enumerate(faces) if f['default'] and i in row]
            block = matrix[np.ix_([row[i] for i in defaults], [row[i] for i in defaults])]
            for n, i in enumerate(defaults):
                near = [faces[defaults[j]]['family'] for j in np.argsort(block[n], kind='stable') if j != n and block[n, j] < noise]
                if near: out.setdefault(faces[i]['family'], {})[script] = near
        family_twins.cache = out; save(STYLE/'twins.json', {'noise': noise, 'families': out})
    return family_twins.cache


def own_twins(twin_map, families):
    """The twin map kept to `families` on both sides: families outside are dropped from every list, and scripts and
    families left with nothing are dropped with them."""
    kept = {}
    for family, scripts in twin_map.items():
        if family not in families: continue
        near = {script: [f for f in listed if f in families] for script, listed in scripts.items()}
        near = {script: listed for script, listed in near.items() if listed}
        if near: kept[family] = near
    return kept


def export_catalog(run, source='pillow', bits=4):
    """Per-face Google Fonts catalog (version 3): every face with its references, weight, style and script coverage.
    Default faces list, per script, the families whose letters there are indistinguishable from their own (closer than 95%
    of one face's re-renders), so the page folds kinds of one family into a row: IBM Plex Sans KR under IBM Plex Sans for Latin,
    while Noto Sans Arabic and Noto Kufi Arabic, which share Latin letters, stay apart for Arabic. Accuracy credits only
    the stricter median twins."""
    import base64
    from train.encoder_catalog import preparation_hash, read_catalog
    encoder = ROOT/'.data/style'/run/'encoder.json'; model, _, _ = load_run(run, exported=True); vectors, keys = references(model, source)
    sizes = sorted({s.get('size', 48) for name in {'pillow': ['references'], 'browser': ['references-browser'], 'mixed': ['references', 'references-browser']}[source] for s in load_references(name)[0]['samples']})
    inventory = read(ROOT/'bench/corpus.json'); by_id = {f['id']: f for f in inventory['families'] if not f['excluded']}
    faces = read(STYLE/'faces.json')['faces']
    chosen = sorted({f for f, _ in keys}, key=lambda i: (faces[i]['family'], faces[i]['italic'], faces[i]['weight'])); index = {f: n for n, f in enumerate(chosen)}
    # Google's faces list only Google twins: the file-built catalogs list theirs across every catalog, and the page folds a
    # pair when either side names the other, so the default download carries no ids it cannot use.
    twins = own_twins(family_twins(), {faces[i]['family'] for i in chosen}); twins = {i: twins[faces[i]['family']] for i in chosen if faces[i]['default'] and faces[i]['family'] in twins}
    entries = []
    for i in chosen:
        f = faces[i]; family = by_id[f['family']]
        entry = {'id':f['id'],'familyId':f['family'],'family':family['family'],'styleName':style_name(f['weight'], f['italic']),'weight':f['weight'],'style':'italic' if f['italic'] else 'normal',
                 'scripts':sorted(family['alphabets'])}
        if f['default']: entry.update(default=True, axes=f['axes'], sourcePath=family['selected'], sourceBlob=next(x['blob'] for x in family['faces'] if x['path'] == family['selected']))
        if i in twins: entry['twins'] = twins[i]
        entries.append(entry)
    entries = labelled(entries, set(read(LISTING)['delisted']))  # each face under the weight Google serves it at; delisted families marked
    if sorted(e['familyId'] for e in entries if e.get('default')) != sorted({e['familyId'] for e in entries}): raise ValueError('Every family needs exactly one default face')
    # Four bits a dimension rank nearly as eight (bench/style.md, Quantization) at half the download; six keep the last two points of first place.
    levels = 2**(bits - 1) - 1; rows = vectors/np.linalg.norm(vectors, axis=1, keepdims=True); scales = np.maximum(np.abs(rows).max(1)/levels, 1e-12)
    packed = np.round(rows/scales[:, None]).clip(-levels, levels).astype(np.int8)
    catalog = {'version':3,'kind':'font-catalog','encoderSha256':sha(encoder),'preparationSha256':preparation_hash(read(encoder)['preparation']),
               'dimensions':model.head.out_features,'sourceCommit':inventory['commit'],'referenceMethod':f'faces-cases-cover-{"digits-" if any(kind == "digits" for _, kind in keys) else ""}scripts-{source}-{"-".join(map(str, sizes))}','faces':entries,
               'vectors':{'encoding':f'int{bits}-base64','shape':list(packed.shape),'data':base64.b64encode(pack_bits(packed, bits)).decode(),
                          'scales':[float(f'{v:.6g}') for v in scales],'owners':[index[f] for f, _ in keys]}}
    target = ROOT/'.data/style'/run/'google-fonts.json'; save(target, catalog)
    decoded, owners, labels = read_catalog(read(target), encoder)
    if labels != [e['id'] for e in entries] or len(decoded) != len(keys): raise ValueError('Catalog round trip failed')
    print('Catalog', len(entries), 'faces', len(keys), 'references', target.stat().st_size, 'bytes', flush=True)
    return target


def compare_references(run):
    """Choose the catalog reference renderer on development families only."""
    setup = Setup(['train']); model, heads, _ = load_run(run); out = {}
    for source in ['pillow', 'browser', 'mixed']:
        r = evaluate(model, heads, setup, ['development'], source=source)['scriptFiltered']['all']
        out[source] = {k: r.get(k) for k in ['count', 'twin5', 'twin1', 'top5', 'category', 'faceWeightError', 'faceWeightBias', 'faceItalic']}
        print(source, out[source], flush=True)
    chosen = max(out, key=lambda k: (out[k]['twin5'], -abs(out[k]['faceWeightBias'])))
    save(ROOT/'bench/style-references.json', {'run': run, 'chosen': chosen, 'results': out,
         'criterion': 'Development top-5 (twins counted); ties prefer the smaller signed weight bias. Test families excluded.'})
    return chosen


SCOPES = {'bench': 'Frozen Chromium benchmark (seen, development-selection and held-out test families) against per-face references of all 2,004 families.',
          'catalog': 'Catalog benchmark, test role: every family, on text never used in training or selection, against per-face references of all 2,004 families.'}
DEMO_SCOPES = {'bench': '5–10 character Chromium crops of 300 unseen Google Fonts families (all conditions and scripts; identical designs counted)',
               'catalog': '5–10 character Chromium crops of every Google Fonts family, on text it never trained on (all conditions and scripts; identical designs counted)'}


def final(runs, source='pillow'):
    """The runs' benchmark (run_benchmark: frozen, or the catalog test for runs trained on every family), them against the
    interim and the previous encoder, same per-face catalog of all families, ranked as the page ranks (`use`). The sketch slice draws development and test
    families, which a whole-catalog run has seen clean: for it the figure bounds drawings from above only."""
    from train.encoder import load_encoder
    benchmarks = {run: run_benchmark(run) for run in runs}
    if len(set(benchmarks.values())) != 1: raise ValueError('Runs measured on different benchmarks: ' + str(benchmarks))
    name = benchmarks[runs[0]]; roles = ['seen', 'development', 'test'] if name == 'bench' else ['test']
    setup = Setup(['train']); reports = {}
    def measure(model, heads):
        catalog = references(model, source); torch.mps.empty_cache()  # embedded once per encoder for its three reads
        return {'results': evaluate(model, heads, setup, roles, name=name, source=source, catalog=catalog, use=True), 'samples': samples(model, heads, setup, source=source, catalog=catalog),
                'sketch': evaluate(model, heads, setup, ['development', 'test'], name='bench-sketch', source=source, catalog=catalog, use=True)}
    for run in runs:
        model, heads, state = load_run(run, exported=True)
        reports[run] = {'run': run, 'step': state['step'], 'architecture': architecture_of(state), 'encoderSha256': sha(ROOT/'.data/style'/run/'encoder.json'), **measure(model, heads)}
    for label, path in [('interim', ROOT/'.data/encoder/case-refine/encoder.json'), ('previous', ROOT/'.data/encoder/retrieval-refine/encoder.json')]:
        reports[label] = {'encoderSha256': sha(path), **measure(load_encoder(path).to('mps'), None)}
    save(ROOT/'bench/style-quality.json', {'benchmark': name, 'benchmarkSha256': sha(STYLE/f'{name}.json'), 'sketchSha256': sha(STYLE/'bench-sketch.json'), 'referenceSource': source,
         'referencesSha256': {label: sha(STYLE/f'{label}.json') for label in ['references', 'references-browser'] if (STYLE/f'{label}.json').exists()}, 'reports': reports,
         'scope': SCOPES[name] + ' Twins: pairwise letter-by-letter distance below the renderer noise median. Synthetic, not screenshots.'})
    return reports


def photos(runs, source='browser'):
    """The packed photographs read for each run's exported model against the Google references: development (trained on
    since the sixth step) and final (never trained on), twin credit as the main report. A comparison between runs, not a
    report: bench/photos.md quotes scripts/whatfontis.mjs, the page's read across every catalog."""
    setup = Setup(['train']); out = {}
    for run in runs:
        model, heads, _ = load_run(run, exported=True); catalog = references(model, source); torch.mps.empty_cache(); out[run] = {}
        for part, role in [('development', 'development'), ('final', 'final')]:
            if not (STYLE/f'photos-{part}.json').exists(): continue
            r = evaluate(model, heads, setup, [role], name=f'photos-{part}', source=source, catalog=catalog)['scriptFiltered']['all']
            out[run][part] = r; print(f"{run} photographs {part}: {r['count']} images, top5 {100*r['twin5']:.1f} first {100*r['twin1']:.1f}", flush=True)
    return out


def breakdown(run):
    """Held-out families by requirement: length, Google category and style tag against every reference; capitals searched
    among lowercase references only and the reverse; other scripts among Latin only. The shipped catalog holds every case
    and script, so the cross rows measure what a catalog with fewer references still finds."""
    setup = Setup(['train']); model, heads, _ = load_run(run, exported=True); keep = lambda r: {k: r[k] for k in ['count', 'twin5', 'twin1', 'top5', 'top1'] if k in r}
    name = run_benchmark(run); catalog = references(model, 'browser'); torch.mps.empty_cache()
    full = evaluate(model, heads, setup, ['test'], name=name, source='browser', catalog=catalog, use=True)['scriptFiltered']
    groups = {k: keep(v) for k, v in full.items() if k.split('/')[0] in ('long', 'case', 'script', 'slice', 'style', 'tag')}; cross = {}
    for label, kinds, group in [('capitalsFromLowercase', {'Latn-lower'}, 'case/upper'), ('lowercaseFromCapitals', {'Latn-upper'}, 'case/lower'),
                               ('otherScriptsFromLatin', {'Latn-lower', 'Latn-upper'}, 'case/native'), ('hanziFromLatin', {'Latn-lower', 'Latn-upper'}, 'slice/hanzi')]:
        cross[label] = {'references': sorted(kinds), 'queries': group, **keep(evaluate(model, heads, setup, ['test'], name=name, source='browser', kinds=kinds, catalog=catalog, use=True)['scriptFiltered'][group])}
        print(label, cross[label], flush=True)
    save(ROOT/'bench/style-breakdown.json', {'run': run, 'encoderSha256': sha(ROOT/'.data/style'/run/'encoder.json'), 'benchmark': name, 'benchmarkSha256': sha(STYLE/f'{name}.json'),
         'referencesSha256': sha(STYLE/'references-browser.json'), 'groups': groups, 'cross': cross,
         'scope': {'bench': 'Held-out test families, frozen Chromium benchmark', 'catalog': 'Every family on text never trained on, catalog benchmark test role'}[name]
                  + ', script-aware search; twin5/twin1 credit identical designs as the main report does. Tags: Google style tags weighted at least 50.'})
    return groups, cross


def deploy(run):
    """Ship the selected run: encoder (with heads), checkpoint and per-face catalog into models/encoder, and quote it."""
    source = ROOT/'.data/style'/run; target = ROOT/'models/encoder'; measured(run)
    for file in ['encoder.json', 'google-fonts.json', 'best.pt']: shutil.copyfile(source/file, target/file)
    quote(run)


def measured(run):
    """The final report and the run's benchmark, once the report holds this very export of the run."""
    source = ROOT/'.data/style'/run; report = read(ROOT/'bench/style-quality.json'); name = run_benchmark(run)
    if run not in report['reports'] or report.get('benchmark', 'bench') != name: raise ValueError('Run missing from the final report of its benchmark')
    if report['reports'][run]['encoderSha256'] != sha(source/'encoder.json'): raise ValueError('The final report measured another export of this run')
    return report, name


def quote(run):
    """The accuracy the page shows: the test role of the run's benchmark in the final report, bound to the shipped bytes.
    On its own for a shipped catalog that gained rows since, once `final` has read the run against references with them."""
    target = ROOT/'models/encoder'; report, name = measured(run)
    if sha(target/'encoder.json') != report['reports'][run]['encoderSha256']: raise ValueError('Another run is shipped')
    test = report['reports'][run]['results']['scriptFiltered']['role/test']
    # The page quotes these; bench/style-breakdown.json adds held-out case and script figures.
    report['demo'] = {'encoderSha256':sha(target/'encoder.json'),'catalogSha256':sha(target/'google-fonts.json'),
                      'metrics':{'top1':test['twin1'],'top5Accuracy':test['twin5'],'faceWeightError':test.get('faceWeightError'),'faceItalic':test.get('faceItalic'),
                                 'drawnTop5':report['reports'][run]['sketch']['scriptFiltered']['all']['twin5'],
                                 'scope':DEMO_SCOPES[name]}}
    save(ROOT/'bench/style-quality.json', report); print('Quoted', run, report['demo'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['train', 'export', 'catalog', 'twins', 'final', 'photos', 'deploy', 'quote', 'compare', 'breakdown', 'project']); p.add_argument('--run', default='evaluation')
    p.add_argument('--roles', default='train'); p.add_argument('--steps', type=int, default=30000); p.add_argument('--workers', type=int, default=12); p.add_argument('--check', type=int, default=2500); p.add_argument('--architecture', choices=list(ARCHITECTURES), default=CORPUS_ARCH); p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--drawn', type=float, default=0.0); p.add_argument('--photo', type=float, default=0.0); p.add_argument('--cluster', type=int, default=0, help='bits: fold and cluster the warm model, retrain its codebooks'); p.add_argument('--confused', action='store_true', help='partners also from the model\'s own nearest proxies, refreshed each check'); p.add_argument('--clean', type=float, default=0.0, help='share of views read through the page\'s cleaner'); p.add_argument('--arc', type=float, default=0.0, help='share of damaged views set along a circle'); p.add_argument('--pairs', type=float, default=0.0); p.add_argument('--answers', type=int, default=0, help='views a step from forum requests and the previews that answered them'); p.add_argument('--matched', action='store_true', help='look-alikes set in the same letters, size and damage'); p.add_argument('--marks', type=float, default=0.0, help='chance of a face\'s second view showing digits and punctuation'); p.add_argument('--distill', type=float, default=DISTILL); p.add_argument('--cut', type=int, default=PARTS, help='shares a batch is taken in: more hold less memory'); p.add_argument('--seed', type=int); p.add_argument('--dimensions', type=int, default=64); p.add_argument('--select', default='bench:development'); p.add_argument('--source', choices=['pillow', 'browser', 'mixed'], default='pillow'); p.add_argument('--bits', type=int, choices=[4, 6, 8], default=4, help='bits a catalog number')
    p.add_argument('--warm', default=str(ROOT/'.data/encoder/case-refine/best.pt')); p.add_argument('--teacher'); a = p.parse_args()
    if a.warm == 'none': a.warm = None
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available(): raise ValueError('MPS unavailable')
    if a.command == 'train': train(a.run, a.roles.split(','), a.steps, a.warm, a.workers, a.check, a.architecture, a.lr, a.drawn, a.pairs, a.seed, a.select, a.photo, a.teacher, a.dimensions, a.cluster, a.confused, a.clean, a.arc, a.answers, a.matched, a.distill, a.marks, a.cut)
    elif a.command == 'export': export_run(a.run)
    elif a.command == 'project': project(a.run, a.dimensions)
    elif a.command == 'catalog': export_catalog(a.run, source=a.source, bits=a.bits)
    elif a.command == 'twins': print('Twins of', len(family_twins()), 'families in .data/style/twins.json')
    elif a.command == 'compare': compare_references(a.run)
    elif a.command == 'deploy': deploy(a.run)
    elif a.command == 'quote': quote(a.run)
    elif a.command == 'breakdown': breakdown(a.run)
    elif a.command == 'photos': photos(a.run.split(','), a.source)
    else: final(a.run.split(','), a.source)
