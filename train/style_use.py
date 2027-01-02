"""The encoder continued on use. Every earlier step pulled two views of one face together among the faces of a batch; here real
pictures whose font is known (website lines at one pixel a point and two, those of sites visited for a font seldom seen, the forum's answered requests, photographs) are
pulled to their font's own catalog rows by the vote the page ranks with (src/catalog.mjs matchReadings), against every other
family's rows: the loss is the page's own error. Only rows of sources that may train take part (scripts/use-set.mjs): Adobe's
previews and the foundries' specimens are ranked against when a step is chosen, never learned from. Two things keep the drawn
rows where they are: they do not move, and clean renders are held where the model this starts from puts them. The development
pictures are split in two by where they came from; a picture is ranked among the drawn rows and the other half's pictures, which stand for the rows learned from use
(scripts/learned.mjs), so none finds itself or its neighbour. Held-out sites, threads and photographs choose the step, those the
reports read not among them (scripts/popular.mjs --next).

    node scripts/use-set.mjs                              # .data/use: the pictures read so far and the catalogs' rows
    node scripts/python.mjs -m train.style_use pack       # the pictures' windows as the page prepares them: pictures.json and .u8
    node scripts/python.mjs -m train.style_use train --run use-4k --start pangram-30k     # .data/style/use-4k/<step>.pt
"""
import argparse
import base64
import hashlib
import json
import math
import random
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from scripts.corpus import ROOT
from train.encoder_data import save
from train.style import STYLE, load_run

USE = ROOT/'.data/use'
SHARE = {'screens': .35, 'retina': .15, 'forum': .32, 'photos': .18, 'wanted': .35}  # of a batch, over the sets with pictures
SETS = tuple(SHARE)
VOTE = 40          # src/catalog.mjs: a row's vote falls e-fold for every fortieth its likeness is short of 1
WINDOWS = 3        # of a line, its first, middle and last
NEAR = 3000        # rows of other families a picture is ranked among: the rest add nothing at e^-40d
OWN = 64           # and its own font's nearest
TAUGHT = 300       # pictures of a font at most that stand for its learned rows, which count a fiftieth less than drawn ones
WIDTH, HEIGHT, COLUMNS = 128, 48, 24576   # a batch is one of a few shapes: Metal keeps a compiled graph for every one it meets
BATCH, PIECE, CLEAN = 160, 32, 96
KEEP = 25          # steps between the states a stopped run goes on from


def lines(path): return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def half(source):
    """Which half of the development pictures a site, thread or photograph is in."""
    return int(hashlib.sha1(source.encode()).hexdigest()[:8], 16)//10 % 2


def prepare(job):
    """One batch of pictures read as the page reads a crop: (picture's place, its readings' windows), and the pixels."""
    Image.MAX_IMAGE_PIXELS = None; images = []; kept = []
    for place, picture in job:
        try:
            image = Image.open(ROOT/picture['path']).convert('RGBA'); image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB')
        except Exception as error: print(picture['id'], error, flush=True); continue
        if picture.get('box'):
            x0, y0, x1, y1 = map(int, picture['box']); image = image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)))
        scale = min(1, math.sqrt(4e6/(image.width*image.height)))
        if scale < 1: image = image.resize((max(1, int(image.width*scale)), max(1, int(image.height*scale))))
        images.append({'width': image.width, 'height': image.height, 'pixels': base64.b64encode(image.tobytes()).decode()}); kept.append(place)
    out = subprocess.run(['node', str(ROOT/'scripts/photo-prepare.mjs')], input=json.dumps(images), text=True, capture_output=True, check=True)
    found = []; chunks = []; offset = 0
    for place, readings in zip(kept, json.loads(out.stdout)):
        rows = []
        for reading in readings:
            windows = []
            for w in reading['windows'][:6]: raw = base64.b64decode(w['pixels']); windows.append([offset, w['width'], w['height']]); chunks.append(raw); offset += len(raw)
            if windows: rows.append(windows)
        found.append((place, rows))
    return found, b''.join(chunks)


def pack(workers=6):
    pictures = lines(USE/'pictures.jsonl'); chosen = {(s, i) for s, ids in json.loads((USE/'choose.json').read_text()).items() for i in ids}
    jobs = [(i, p) for i, p in enumerate(pictures) if p['role'] == 'development' or (p['set'], p['id']) in chosen]; size = 48; out = []; offset = 0
    with open(USE/'pictures.u8', 'wb') as stream, ProcessPoolExecutor(workers) as pool:
        for found, raw in pool.map(prepare, [jobs[k:k + size] for k in range(0, len(jobs), size)]):
            stream.write(raw); out += [[place, [[[o + offset, w, h] for o, w, h in windows] for windows in rows]] for place, rows in found]; offset += len(raw)
    save(USE/'pictures.json', out); print(len(out), 'pictures,', offset, 'bytes', flush=True)


def few(windows): return windows if len(windows) <= WINDOWS else [windows[0], windows[len(windows)//2], windows[-1]]


class Views(Sequence):
    """The windows of each view of a packed set, in the order the views come, as numbers: a million of them as lists of lists hold a gigabyte."""
    def __init__(self, windows):
        source = np.array([w['source'] for w in windows]); self.at = np.array([[w['offset'], w['width'], w['height']] for w in windows], np.int64)
        _, first, view = np.unique(source, return_index=True, return_inverse=True); place = np.argsort(np.argsort(first))[view]
        self.at = self.at[np.argsort(place, kind='stable')]; self.starts = np.concatenate([[0], np.cumsum(np.bincount(place))])
    def __len__(self): return len(self.starts) - 1
    def __getitem__(self, i): return self.at[self.starts[i]:self.starts[i + 1]].tolist()


class Rows:
    """The catalogs' rows, each family's twins, and which rows a script may take."""
    def __init__(self, device):
        about = json.loads((USE/'rows.json').read_text()); self.device = device; self.count = len(about['names']); self.index = {name: i for i, name in enumerate(about['names'])}
        self.vectors = torch.from_numpy(np.fromfile(USE/'rows.f32', np.float32).reshape(len(about['family']), -1)).to(device); self.family = torch.tensor(about['family'], device=device)
        self.learned = torch.tensor(about['learned'], device=device).bool(); self.trains = torch.tensor(about['trains'], device=device).bool() & ~self.learned; self.level = torch.tensor(about['level'], device=device, dtype=torch.float32); self.popular = torch.tensor(about['popular'], device=device)
        self.twins = [about['twins'].get(str(i), []) for i in range(self.count)]; self.scripts = [set(s.split(',')) for s in about['scripts']]; self.script = torch.tensor(about['script'], device=device); self.masks = {}
        drawn = torch.zeros(self.count, device=device).index_add(0, self.family, (~self.learned).float())
        self.weight = torch.where(self.learned, 1., (4/drawn.clamp(min=4)).sqrt()[self.family])  # past four, a family's drawn rows count as their root

    def of(self, scripts):
        for s in set(scripts) - set(self.masks): self.masks[s] = torch.tensor([('*' in held or s in held) for held in self.scripts], device=self.device)[self.script]
        return torch.stack([self.masks[s] for s in scripts])

    def place(self, family):
        """A family's number: DaFont's own, else the other catalogs' of that name, else DaFont's."""
        return self.index.get(family, self.index.get(family.removeprefix('d:'), self.index.get('d:' + family)))

    def right(self, families):
        good = torch.zeros((len(families), self.count), dtype=torch.bool, device=self.device)
        for i, f in enumerate(families): good[i, [f, *self.twins[f]]] = True
        return good


def embed(model, readings, pixels, device):
    """One unit vector a reading, the mean of its windows'. Windows are read beside others of their width, blank ones filling the batch."""
    flat = [w for windows in readings for w in windows]; own = np.array([i for i, windows in enumerate(readings) for _ in windows]); order = sorted(range(len(flat)), key=lambda i: flat[i][1]); out = []; at = 0
    while at < len(order):
        width = -(-flat[order[at]][1]//WIDTH)*WIDTH; n = COLUMNS//width; part = [j for j in order[at:at + n] if flat[j][1] <= width]
        x = np.ones((n, 1, HEIGHT, width), np.float32); sizes = np.full((n, 2), 8, np.int64); sizes[:, 0] = HEIGHT
        for k, j in enumerate(part): offset, w, h = flat[j]; x[k, 0, :h, :w] = pixels[offset:offset + w*h].reshape(h, w)/np.float32(255); sizes[k] = h, w
        out.append(F.normalize(model(torch.from_numpy(x).to(device), torch.from_numpy(sizes).to(device)), dim=1)[:len(part)]); at += len(part)
    e = torch.cat(out); return F.normalize(torch.zeros(len(readings), e.shape[1], device=device).index_add(0, torch.from_numpy(own[order]).to(device), e), dim=1)


def turns(own, count, device):
    """For each of a picture's readings in turn, every picture's: the last again where it has fewer."""
    sizes = [0]*count
    for picture in own: sizes[picture] += 1
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    return [torch.tensor([f + min(j, s - 1) for f, s in zip(first, sizes)], device=device) for j in range(max(sizes))]


def likely(votes, top, level):
    """The page's score, times its vote's 40: a family's votes, and its use by the doubt the best likeness leaves."""
    return torch.log(votes.clamp(min=1e-30)) + VOTE*(1 - top).clamp(max=.1)[:, None]/22*level[None]


def voted(e, own, count, scripts, rows):
    """Every family's score for every picture, over all the catalogs' rows, each row at the better of the picture's readings."""
    best = None
    for turn in turns(own, count, rows.device): near = e[turn] @ rows.vectors.T; best = near if best is None else torch.maximum(best, near)
    mask = rows.of(scripts); votes = torch.zeros(count, rows.count, device=rows.device).index_add(1, rows.family, torch.exp(VOTE*(best.clamp(max=1) - 1))*mask*rows.weight)
    return likely(votes, torch.where(mask, best, -1.).amax(1), rows.level)


def voted_near(e, own, count, scripts, good, rows, taught):
    """The same over the drawn rows that may train and the other half's pictures, each picture's nearest alone, its own font's among them, for
    the gradient: memory for 3,064 rows a picture, not for every one."""
    vectors, families = taught; each = turns(own, count, rows.device)
    with torch.no_grad():
        mask = rows.of(scripts) & rows.trains; best = None
        for turn in each: near = torch.cat([(e[turn] @ rows.vectors.T).masked_fill(~mask, -1), e[turn] @ vectors.T], 1); best = near if best is None else torch.maximum(best, near)
        family = torch.cat([rows.family, families]); top, at = best.topk(NEAR, 1); mine, own_at = best.masked_fill(~good[:, family], -1).topk(OWN, 1)
        doubled = good[torch.arange(count, device=rows.device)[:, None], family[at]]  # the font's own rows are counted from `mine`, not twice
        at = torch.cat([at, own_at], 1); live = torch.cat([(top > -1) & ~doubled, mine > -1], 1); weight = torch.cat([rows.weight, torch.ones(len(families), device=rows.device)])[at]*live
        near_rows = torch.cat([rows.vectors, vectors])[at]; near_family = family[at]
    score = None
    for turn in each: s = torch.einsum('nd,nkd->nk', e[turn], near_rows); score = s if score is None else torch.maximum(score, s)
    votes = torch.zeros(count, rows.count, device=rows.device).scatter_add(1, near_family, torch.exp(VOTE*(score.clamp(max=1) - 1))*weight)
    return votes, torch.where(live, score, -1.).amax(1)


def loaded(rows):
    """The packed pictures: development ones by set, half and family, and those a step is chosen by."""
    pictures = lines(USE/'pictures.jsonl'); learn = {s: ({}, {}) for s in SETS}; choose = {s: [] for s in SETS}
    for place, readings in json.loads((USE/'pictures.json').read_text()):
        p = pictures[place]; family = rows.place(p['family'])
        if family is None or not readings: continue
        item = ([few(windows) for windows in readings], family, p['script'], min(p['at'], len(readings) - 1))
        if p['role'] == 'development': learn[p['set']][half(p['from'])].setdefault(family, []).append(item)
        else: choose[p['set']].append(item)
    return learn, choose


def shares(learn):
    """What part of a batch each set gives: those without pictures leave theirs to the others."""
    have = {s: part for s, part in SHARE.items() if all(learn[s])}; return {s: round(part/sum(have.values()), 4) for s, part in have.items()}


def renders(rows, count=2000):
    """The catalog benchmark's validation renders of fonts the rows hold."""
    manifest = json.loads((STYLE/'catalog.json').read_text()); windows = {}; out = []
    for w in manifest['windows']: windows.setdefault(w['source'], []).append([w['offset'], w['width'], w['height']])
    for i, sample in enumerate(manifest['samples']):
        family = rows.index.get(sample['family'])
        if family is not None and i in windows and sample['role'] == 'validation': out.append(([few(windows[i])], family, sample['script'], 0))
    random.Random(0).shuffle(out); return out[:count]


def read(model, choose, pixels, rows):
    """First, top five and top twenty in Popular and in All, for each set."""
    model.eval(); out = {}
    with torch.no_grad():
        for name, items in choose.items():
            hits = {'popular': [0, 0, 0], 'all': [0, 0, 0]}
            for b in range(0, len(items), 64):
                part = items[b:b + 64]; own = [i for i, item in enumerate(part) for _ in item[0]]
                scores = voted(embed(model, [r for item in part for r in item[0]], pixels[name], rows.device), own, len(part), [item[2] for item in part], rows)
                for where, counted in hits.items():
                    shown = scores.masked_fill(~rows.popular[None], -1e9) if where == 'popular' else scores
                    for i, (_, family, *_) in enumerate(part):
                        best = shown[i, [family, *rows.twins[family]]].max(); rank = int((shown[i] > best).sum())
                        if best > -1e8:
                            for k, n in enumerate((1, 5, 20)): counted[k] += rank < n
            out[name] = {where: [round(100*n/max(1, len(items)), 1) for n in counted] for where, counted in hits.items()}
    if rows.device == 'mps': torch.mps.empty_cache()
    frozen(model.train()); return out


def frozen(model):
    for norm in model.norms: norm.eval()  # the running statistics stay those of the model this starts from
    return model


def train(run, start, steps=4000, lr=2e-4, hold=10., check=500, seed=1, device='mps'):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rows = Rows(device); learn, choose = loaded(rows); real = np.memmap(USE/'pictures.u8', dtype=np.uint8, mode='r'); pixels = {s: real for s in SETS}
    choose['renders'] = renders(rows); pixels['renders'] = np.memmap(STYLE/'catalog.u8', dtype=np.uint8, mode='r')
    print({s: [sum(map(len, h.values())) for h in halves] for s, halves in learn.items()}, 'to learn from;', {s: len(l) for s, l in choose.items()}, 'to choose by', flush=True)
    model, _, state = load_run(start, device); teacher, _, _ = load_run(start, device); teacher.requires_grad_(False); out = STYLE/run; out.mkdir(parents=True, exist_ok=True)
    left = out/'last.pt'
    if not left.exists(): print(start, read(model, choose, pixels, rows), flush=True)
    clean = []
    for name in ('references', 'references-browser'):
        clean.append((np.memmap(STYLE/f'{name}.u8', dtype=np.uint8, mode='r'), Views(json.loads((STYLE/f'{name}.json').read_text())['windows'])))
    # The other half's pictures as the starting model sees them: kept beside the run, so one that goes on does not embed them again.
    taught = []; store = out/'taught.pt'; model.eval()
    if left.exists() and store.exists(): taught = [(e.to(device), f.to(device)) for e, f in torch.load(store, map_location='cpu')]
    with torch.no_grad():
        for h in (0, 1) if not taught else ():
            items = [(item[0][item[3]], family) for s in SETS for family, held in learn[s][h].items() for item in (held if len(held) <= TAUGHT else random.sample(held, TAUGHT))]
            taught.append((torch.cat([embed(model, [windows for windows, _ in items[k:k + 256]], real, device) for k in range(0, len(items), 256)])*.98, torch.tensor([f for _, f in items], device=device)))
    torch.save([(e.cpu(), f.cpu()) for e, f in taught], store)
    frozen(model.train())
    # A font is drawn by the root of how often it was met: the common ones most, no one of them everything.
    pools = {(s, h): (list(learn[s][h].values()), np.cumsum([math.sqrt(len(held)) for held in learn[s][h].values()])) for s in SETS for h in (0, 1)}
    def draw(s, h, n):
        fonts, reach = pools[s, h]; return [random.choice(fonts[min(len(fonts) - 1, int(np.searchsorted(reach, random.random()*reach[-1])))]) for _ in range(n)]
    share = shares(learn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); log = []; began = time.time(); told = {'start': start, 'steps': steps, 'lr': lr, 'hold': hold, 'seed': seed, 'share': share, 'pictures': sum(len(held) for s in SETS for h in learn[s] for held in h.values())}
    save(out/'progress.json', {'run': run, 'roles': json.loads((STYLE/start/'progress.json').read_text())['roles'], 'steps': steps, 'warm': f'.data/style/{start}/best.pt', 'use': told})  # the families it has seen are its start's: train.style final picks their benchmark
    # A run stopped by the machine goes on from its last saved step, its dice where they were.
    done = 0
    if left.exists():
        kept = torch.load(left, map_location='cpu', weights_only=False)
        if kept['use'] != told: raise SystemExit(f'{left} is another run\'s: {kept["use"]}')
        model.load_state_dict(kept['state']); optimizer.load_state_dict(kept['optimizer']); random.setstate(kept['dice']); done = kept['step']; print('on from step', done, flush=True)
    for step in range(done + 1, steps + 1):
        for group in optimizer.param_groups: group['lr'] = lr*min(1, step/100)*(.5 + .5*math.cos(math.pi*step/steps))
        h = step % 2; batch = [item for s, part in share.items() for item in draw(s, h, round(BATCH*part))]; random.shuffle(batch); optimizer.zero_grad(); lost = []; drift = 0.
        for k in range(0, len(batch), PIECE):
            part = batch[k:k + PIECE]; own = [i for i, item in enumerate(part) for _ in item[0]]; good = rows.right([item[1] for item in part])
            votes, top = voted_near(embed(model, [r for item in part for r in item[0]], real, device), own, len(part), [item[2] for item in part], good, rows, taught[1 - h])
            scores = likely(votes, top.detach(), rows.level); found = (votes*good).sum(1) > 0
            loss = (torch.logsumexp(scores, 1) - torch.logsumexp(scores.masked_fill(~good, -1e4), 1)).clamp(max=12)*found; (loss.sum()/len(batch)).backward(); lost += loss.detach().tolist()
        source, held = clean[step % 2]; views = [few(w) for w in random.sample(held, CLEAN)]
        for k in range(0, CLEAN, PIECE):
            with torch.no_grad(): there = embed(teacher, views[k:k + PIECE], source, device)
            moved = (1 - (embed(model, views[k:k + PIECE], source, device)*there).sum(1)).sum()/CLEAN; (hold*moved).backward(); drift += moved.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step(); log.append((float(np.mean(lost)), drift))
        if step % 50 == 0 and device == 'mps': torch.mps.empty_cache()
        if step % 100 == 0: print(step, 'vote %.3f, renders moved %.4f' % tuple(np.mean(log[-100:], 0)), f'{time.time() - began:.0f} s' + (f', {torch.mps.driver_allocated_memory()/2**30:.1f} GB' if device == 'mps' else ''), flush=True)
        if step % check == 0 or step == steps:
            print('  ', read(model, choose, pixels, rows), flush=True)
            torch.save({**state, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 'step': step, 'use': told}, out/f'{step}.pt')
        if step % KEEP == 0 or step == steps:  # after the check: a run stopped in one goes back before it
            torch.save({'state': model.state_dict(), 'optimizer': optimizer.state_dict(), 'dice': random.getstate(), 'step': step, 'use': told}, out/'next.pt'); (out/'next.pt').replace(left)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); commands = parser.add_subparsers(dest='command', required=True); commands.add_parser('pack')
    options = commands.add_parser('train'); options.add_argument('--run', required=True); options.add_argument('--start', default='pangram-30k'); options.add_argument('--steps', type=int, default=4000); options.add_argument('--lr', type=float, default=2e-4); options.add_argument('--hold', type=float, default=10.)
    a = parser.parse_args()
    if a.command == 'pack': pack()
    else: train(a.run, a.start, a.steps, a.lr, a.hold)
