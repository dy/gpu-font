"""Whether a website's picture shows the line its record names. The browser says which font drew a line, not that anything can be
seen of it: a cookie notice lies over it, a slide has faded out, a page under a dialog is blurred. macOS Vision reads each
picture, enlarged and its contrast stretched, and the text is compared with the page's own; which font it is plays no part.
Writes seen.jsonl beside the records: {image, seen, read}, where `seen` is the share of the line's letters and digits that were
read in their order, or null where Vision has no language for the script (then only an empty picture counts as unseen: 0).
    python -m scripts.web_seen [.data/screens] [--only images.txt] [--workers 6]        # macOS only (pyobjc-framework-Vision)
"""
import argparse
import json
import re
import unicodedata
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

# What to read each script with; Chinese characters are Japanese as often, and Vision reads those of one language badly in the other.
LANGUAGES = {'Hang': [['ko-KR']], 'Hira': [['ja-JP']], 'Kana': [['ja-JP']], 'Hani': [['ja-JP'], ['zh-Hans'], ['zh-Hant']], 'Cyrl': [['ru-RU', 'uk-UA']], 'Thai': [['th-TH']], 'Arab': [['ar-SA']], 'Latn': [['en-US', 'vi-VT', 'pl-PL', 'tr-TR', 'de-DE', 'fr-FR']]}
BLOCKS = [('Hang', r'[\uac00-\ud7af\u1100-\u11ff]'), ('Hira', r'[\u3040-\u309f]'), ('Kana', r'[\u30a0-\u30ff]'), ('Hani', r'[\u4e00-\u9fff]'), ('Cyrl', r'[\u0400-\u04ff]'), ('Thai', r'[\u0e00-\u0e7f]'), ('Arab', r'[\u0600-\u06ff]'), ('Latn', r'[A-Za-z0-9\u00c0-\u024f\u1e00-\u1eff]')]
PERSIAN = str.maketrans('\u06cc\u06a9\u06c1\u06be\u0629', '\u064a\u0643\u0647\u0647\u0647')  # yeh, kaf, heh: one letter under several codes
SEEN = .6  # the share of a line's letters and digits that must be read for its picture to count
FLAT = 12  # levels of grey: a picture whose lightest and darkest hundredth are nearer than this shows nothing


def script_of(text):
    """The script most of the letters are in, None for one Vision cannot read."""
    letters = [c for c in text if c.isalnum()]
    counts = {name: sum(1 for c in letters if re.match(pattern, c)) for name, pattern in BLOCKS}
    name = max(counts, key=counts.get)
    return name if letters and counts[name] * 2 >= len(letters) else None


def plain(text):
    """Letters and digits alone, without case or accents: a style sheet may set a line in capitals."""
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()).translate(PERSIAN) if c.isalnum())


def share(wanted, read):
    """How much of `wanted` is in `read`, in order, in runs of two and more unless it is that short."""
    a, b = plain(wanted), plain(read)
    if not a: return None
    least = min(2, len(a))
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if m.size >= least) / len(a)


def flat(grey):
    import numpy as np
    low, high = np.percentile(np.asarray(grey), [1, 99])
    return high - low < FLAT


def recognise(image, languages):
    import Foundation
    import Vision
    from io import BytesIO
    stream = BytesIO(); image.save(stream, 'PNG', compress_level=1); data = stream.getvalue()
    request = Vision.VNRecognizeTextRequest.alloc().init(); request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(languages); request.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(Foundation.NSData.dataWithBytes_length_(data, len(data)), None)
    ok, error = handler.performRequests_error_([request], None)
    if not ok: raise RuntimeError(str(error))
    lines = sorted(request.results() or [], key=lambda o: -(o.boundingBox().origin.y))
    return ' '.join(str(o.topCandidates_(1)[0].string()) for o in lines if o.topCandidates_(1))


def look(job):
    import objc
    from PIL import Image, ImageOps
    path, image, text = job
    with objc.autorelease_pool():
        try: grey = Image.open(path).convert('L')
        except Exception: return {'image': image, 'seen': 0, 'read': None}
        if flat(grey): return {'image': image, 'seen': 0, 'read': ''}
        script = script_of(text)
        if not script: return {'image': image, 'seen': None, 'read': None}
        scale = max(1, min(4, 96/grey.height)); best = {'image': image, 'seen': 0, 'read': ''}
        large = grey.resize((round(grey.width*scale), round(grey.height*scale)), Image.BICUBIC)
        strong = ImageOps.autocontrast(large, cutoff=1)
        for languages in LANGUAGES[script]:
            for picture in (ImageOps.expand(strong, 24, fill=strong.getpixel((0, 0))), ImageOps.invert(strong)):
                read = recognise(picture, languages); seen = share(text, read) or 0
                if seen > best['seen'] or not best['read']: best = {'image': image, 'seen': round(seen, 3), 'read': read}
                if best['seen'] >= .8: return best
        return best


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('folder', nargs='?', default='.data/screens'); parser.add_argument('--only'); parser.add_argument('--workers', type=int, default=6); parser.add_argument('--limit', type=int)
    args = parser.parse_args(); folder = Path(args.folder); out = folder/'seen.jsonl'
    done = {json.loads(line)['image'] for line in out.read_text().splitlines()} if out.exists() else set(); only = [line for line in Path(args.only).read_text().splitlines()] if args.only else None
    records = {}
    for line in (folder/'records.jsonl').open():
        record = json.loads(line); records[record['image']] = record['text']
    jobs = [(str(folder/image), image, records[image]) for image in (only or records) if image in records and image not in done][:args.limit]
    print(f'{len(jobs)} pictures to look at, {len(done)} done', flush=True)
    with out.open('a') as stream, Pool(args.workers, maxtasksperchild=2000) as pool:
        for n, found in enumerate(pool.imap_unordered(look, jobs, chunksize=16), 1):
            stream.write(json.dumps(found, ensure_ascii=False) + '\n')
            if n % 2000 == 0: stream.flush(); print(f'{n}/{len(jobs)}', flush=True)


if __name__ == '__main__': main()
