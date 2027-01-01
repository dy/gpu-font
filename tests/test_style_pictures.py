import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from train.style import Heads, Setup, StoredViews, balance, carried, losses, served_weights, twin_rows
from train.style_pictures import answered, bucket, gallery_of
from train.style_screens import normalize


def setup_of(pictured=1):
    """Two twins and a third face with distances between them, then faces known by pictures."""
    distance = torch.tensor([[0, .001, .3], [.001, 0, .3], [.3, .3, 0]]).half(); n = 3 + pictured
    faces = [{'id': 'a/400', 'weight': 400, 'italic': False, 'family': 'a'}, {'id': 'b/400', 'weight': 400, 'italic': False, 'family': 'b'}, {'id': 'c/700', 'weight': 700, 'italic': True, 'family': 'c'}]
    faces += [{'id': f'dafont:face:{k}', 'weight': None, 'italic': None, 'family': f'dafont:face:{k}'} for k in range(pictured)]
    return SimpleNamespace(faces=faces, train=list(range(n)), position={i: i for i in range(n)}, distance=distance, floor=.005, scripts=['Latn'], category={}, fine_labels={},
                           pictured={f'dafont:face:{k}': 3 + k for k in range(pictured)})


class PicturedFacesTests(unittest.TestCase):
    def test_a_face_known_by_pictures_is_its_own_class_at_no_known_distance(self):
        rows, near = twin_rows(setup_of(), torch.tensor([0, 3]))
        self.assertEqual(near.tolist(), [[True, True, False, False], [False, False, False, True]])
        self.assertTrue(torch.isinf(rows[0, 3])); self.assertTrue(torch.isinf(rows[1, :3]).all())
        self.assertEqual(twin_rows(setup_of(0), torch.tensor([2]))[0].shape, (1, 3))  # a setup with files alone reads the matrix as it is

    def test_it_teaches_identity_and_claims_no_weight_slope_or_geometry(self):
        setup = setup_of(); heads = Heads(['Latn'], ['/Sans/Geometric'], 16); proxies = torch.eye(4, 16); view = [{'face': 3, 'script': 'Latn'}]
        right, wrong = (losses(torch.eye(16)[[k]], heads, proxies, setup, view, 'cpu')[1] for k in (3, 0))
        self.assertLess(float(right['identity']), float(wrong['identity']))
        for part in ('weight', 'italic', 'geometry'): self.assertAlmostEqual(float(right[part]), 0, places=5)
        self.assertGreater(float(losses(torch.eye(16)[[2]], heads, proxies, setup, [{'face': 2, 'script': 'Latn'}], 'cpu')[1]['weight']), 0)

    def test_a_capture_follows_no_teacher(self):
        setup = setup_of(); heads = Heads(['Latn'], ['x'], 16); proxies = torch.eye(4, 16); e = torch.eye(16)[[0, 1]]; follow = torch.eye(16)[[0, 5]]
        told = losses(e, heads, proxies, setup, [{'face': 0, 'script': 'Latn'}, {'face': 1, 'script': 'Latn', 'capture': True}], 'cpu', follow=follow)[1]['distill']
        both = losses(e, heads, proxies, setup, [{'face': 0, 'script': 'Latn'}, {'face': 1, 'script': 'Latn'}], 'cpu', follow=follow)[1]['distill']
        self.assertEqual((float(told), float(both)), (0.0, .5))

    def test_a_request_stands_beside_a_line_of_the_font_that_answered_it(self):
        stored = StoredViews.__new__(StoredViews); stored.pixels = [np.arange(24, dtype=np.uint8)]
        stored.requests = [(0, f, 'Latn', [(0, 4, 3)]) for f in (5, 6, 7)]; stored.shown = {f: [(0, f, 'Latn', [(12, 4, 3)])] for f in (5, 6, 7)}
        views = stored.answers(random.Random(1), 4)
        self.assertEqual(len(views), 4); self.assertEqual([views[0]['face'], views[2]['face']], [views[1]['face'], views[3]['face']]); self.assertNotEqual(views[0]['face'], views[2]['face'])
        self.assertEqual((int(views[0]['windows'][0][0, 0]), int(views[1]['windows'][0][0, 0])), (0, 12)); self.assertTrue(all(v['capture'] for v in views))
        self.assertEqual(stored.answers(random.Random(1), 0), [])


class CarriedProxyTests(unittest.TestCase):
    def test_proxies_follow_their_faces_ids_and_new_faces_wait_for_an_imprint(self):
        setup = setup_of(2); state = {'proxies': torch.tensor([[3.], [1.], [9.]]), 'faces': ['c/700', 'a/400', 'gone/400']}
        rows, have = carried(state, setup)
        self.assertEqual(have.tolist(), [True, False, True, False, False]); self.assertEqual(rows[:, 0].tolist(), [1, 0, 3, 0, 0])

    def test_a_checkpoint_without_ids_holds_the_measured_faces_in_order_or_nothing(self):
        setup = setup_of(1); rows, have = carried({'proxies': torch.arange(3.)[:, None]}, setup)
        self.assertEqual((have.tolist(), rows[:, 0].tolist()), ([True, True, True, False], [0, 1, 2, 0]))
        self.assertFalse(carried({'proxies': torch.zeros(5, 1)}, setup)[1].any())  # another number of faces: none can be told apart


class MatchedPlanTests(unittest.TestCase):
    def plan(self, **options):
        setup = SimpleNamespace(by_family={'a': [0], 'b': [1], 'c': [2]}, neighbours=np.array([[1], [0], [0]]), train=[10, 11, 12],
                                faces={10: {'family': 'a'}, 11: {'family': 'b'}, 12: {'family': 'c'}}, pools={'a': {'Latn': 'abc', 'Cyrl': 'абв'}, 'b': {'Latn': 'abc', 'Grek': 'αβγ'}, 'c': {'Thai': 'กขค'}})
        return Setup.plan(setup, 7, faces=64, **options)()

    def test_look_alikes_are_set_in_the_same_letters_and_a_face_s_own_views_in_different_ones(self):
        specs = self.plan(pairs=True, matched=True); self.assertEqual(len(specs), 128); shared = 0
        for k in range(0, 128, 4):
            anchor, partner = specs[k:k + 2], specs[k + 2:k + 4]
            self.assertNotEqual(anchor[0][2], anchor[1][2]); self.assertEqual(anchor[0][0], anchor[1][0]); self.assertNotEqual(anchor[0][0], partner[0][0])
            if anchor[0][0] == 12: self.assertEqual({s[1] for s in anchor}, {'Thai'}); self.assertTrue(all(s[1] in ('Latn', 'Cyrl') for s in partner))  # no script in common: each its own
            else: shared += 1; self.assertEqual([s[1:] for s in anchor], [s[1:] for s in partner]); self.assertEqual({s[1] for s in anchor}, {'Latn'})
        self.assertGreater(shared, 10)

    def test_the_plain_plan_is_unchanged(self):
        specs = self.plan(); self.assertEqual(len(specs), 128); self.assertEqual(len({s[2] for s in specs}), 128)


class PicturePackTests(unittest.TestCase):
    def request(self, thread, slug='verve', name='Verve', host='www.dafont.com'):
        return {'id': thread, 'identified': [{'name': name, 'url': f'https://{host}/{slug}.font?text=Lovesick+Girls'}], 'files': [{'file': f'{thread}.png'}]}

    def test_a_request_is_its_dafont_face_s_unless_held_out_or_a_family_with_files_has_the_name(self):
        threads = {b: next(t for t in range(600000, 601000) if bucket(t) == b) for b in (0, 1, 2)}
        boxes = {f'{t}.png': {'lines': [{'text': 'LOVESICK', 'box': [0, 0, 90, 20], 'confidence': 1}]} for t in range(600000, 601000)}; known = {'dafont:face:verve': [], 'dafont:face:lobster': []}
        ask = lambda *requests, **options: [(face, role) for _, _, face, _, role in answered(requests, boxes, known, {normalize('Lobster'): 'lobster'}, **options)]
        self.assertEqual(ask(self.request(threads[2])), [('dafont:face:verve', 'request')]); self.assertEqual(ask(self.request(threads[1])), [('dafont:face:verve', 'validation')])
        self.assertEqual(ask(self.request(threads[0]), self.request(threads[2], 'lobster', 'Lobster'), self.request(threads[2], 'unknown'), self.request(threads[2], host='www.myfonts.com')), [])
        self.assertEqual(ask(self.request(threads[2]), bench={threads[2]}), [])

    def test_the_gallery_holds_every_answer_and_the_same_others_each_time(self):
        ids = [f'dafont:face:{k}' for k in range(50)]; answers = {ids[3], ids[40]}; first = gallery_of(ids, answers, 10)
        self.assertEqual(len(first), 10); self.assertTrue(answers <= first); self.assertEqual(first, gallery_of(ids[::-1], answers, 10))


class SelectionTests(unittest.TestCase):
    def test_a_check_below_the_catalog_floor_never_beats_one_above_it(self):
        reads = lambda catalog, top5: {'catalog': catalog, 'requests': {'all': {'top5': top5}}, 'cross': {'a': {'twin5': .6}, 'b': {'twin5': .5}}}
        self.assertAlmostEqual(balance(reads(.93, .4), .93), .475); self.assertGreater(balance(reads(.926, .5), .93), balance(reads(.93, .4), .93))
        self.assertLess(balance(reads(.92, 1), .93), balance(reads(.93, 0), .93))

    def test_labels_carry_the_weights_google_serves(self):
        faces = [{'id': 'alegreyasans/250', 'family': 'alegreyasans', 'weight': 250, 'italic': False}, {'id': 'github-x/275', 'family': 'github-x', 'weight': 275, 'italic': True}]
        self.assertEqual([(f['weight'], f['italic']) for f in served_weights(faces)], [(100, False), (200, True)])


if __name__ == '__main__': unittest.main()
