import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from train import style_use
from train.style import row_votes, with_use


def rows_of(vectors, family, learned, script, scripts, level, twins={}, trains=None):
    folder = Path(tempfile.mkdtemp()); np.asarray(vectors, np.float32).tofile(folder/'rows.f32')
    names = ['alpha', 'd:alpha', 'beta', 'gamma'][:len(level)]
    (folder/'rows.json').write_text(json.dumps({'names': names, 'level': level, 'popular': [True]*len(level), 'family': family, 'learned': learned, 'trains': trains or [1]*len(family), 'script': script, 'scripts': scripts, 'twins': twins}))
    with mock.patch.object(style_use, 'USE', folder): return style_use.Rows('cpu')


def unit(x): x = np.asarray(x, np.float64); return x/np.linalg.norm(x, axis=-1, keepdims=True)


class StyleUse(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(0); self.vectors = unit(random.normal(size=(40, 8))*.35 + np.eye(8)[0]); self.family = [0]*20 + [2]*12 + [3]*8
        self.rows = rows_of(self.vectors, self.family, [0]*18 + [1]*2 + [0]*12 + [1]*8, [0]*36 + [1]*4, ['Latn', 'Cyrl'], [3, 0, 0, 7])

    def test_pictures_are_scored_as_the_page_ranks_them(self):
        # train.style's row_votes and with_use are the ranking tests/test_style.py holds to src/catalog.mjs.
        e = unit(np.random.default_rng(1).normal(size=(2, 8))*.3 + np.eye(8)[0]); got = style_use.voted(torch.tensor(e, dtype=torch.float32), [0, 0], 1, ['Latn'], self.rows)[0].numpy()/style_use.VOTE
        near = (e @ self.vectors.T).max(0); family = np.array(self.family); learned = np.array([0]*18 + [1]*2 + [0]*12 + [1]*8).astype(bool); met = np.array([1]*36 + [0]*4).astype(bool)
        votes = np.array([row_votes(near[(family == f) & met], learned[(family == f) & met]) for f in (0, 2, 3)]); scores = [near[(family == f) & met].max() for f in (0, 2, 3)]
        want = with_use(np.array(scores), np.array([3, 0, 7]), votes)
        np.testing.assert_allclose(got[[0, 2, 3]] - got[0], want - want[0], atol=1e-5)

    def test_the_nearest_rows_score_as_all_of_them(self):
        e = torch.tensor(unit(np.random.default_rng(2).normal(size=(3, 8))*.3 + np.eye(8)[0]), dtype=torch.float32); good = self.rows.right([0, 3]); taught = (self.rows.vectors[32:], self.rows.family[32:])
        with mock.patch.object(style_use, 'NEAR', 38), mock.patch.object(style_use, 'OWN', 20): votes, top = style_use.voted_near(e, [0, 0, 1], 2, ['Latn', 'Latn'], good, self.rows, taught)
        drawn = (~self.rows.learned).numpy(); near = np.stack([(e[:2] @ self.rows.vectors.T).amax(0).numpy(), (e[2:] @ self.rows.vectors.T).amax(0).numpy()]); family = np.array(self.family)
        for i in (0, 1):
            self.assertAlmostEqual(votes[i, 0].item(), row_votes(near[i][(family == 0) & drawn]), places=4)
            self.assertAlmostEqual(votes[i, 3].item(), np.exp(40*(near[i][32:] - 1)).sum(), places=4)  # its rows are the other half's pictures
            self.assertAlmostEqual(top[i].item(), near[i][drawn | (family == 3)].max(), places=5)

    def test_rows_that_may_not_train_give_no_votes(self):
        barred = rows_of(self.vectors, self.family, [0]*40, [0]*40, ['Latn'], [3, 0, 0, 7], trains=[1]*20 + [0]*12 + [1]*8); none = (self.rows.vectors[:0], self.rows.family[:0])
        e = torch.tensor(unit(np.random.default_rng(3).normal(size=(1, 8))*.3 + np.eye(8)[0]), dtype=torch.float32)
        with mock.patch.object(style_use, 'NEAR', 40), mock.patch.object(style_use, 'OWN', 20): votes, top = style_use.voted_near(e, [0], 1, ['Latn'], barred.right([2]), barred, none)
        self.assertEqual(votes[0, 2].item(), 0); self.assertGreater(votes[0, 0].item(), 0)  # not even for a picture of that font
        self.assertAlmostEqual(top[0].item(), (e @ barred.vectors.T)[0, [*range(20), *range(32, 40)]].max().item(), places=5)

    def test_a_family_is_found_by_its_catalog_then_by_its_name(self):
        self.assertEqual([self.rows.place(k) for k in ('alpha', 'd:alpha', 'd:beta', 'gamma', 'delta')], [0, 1, 2, 3, None])

    def test_readings_of_fewer_repeat_their_last(self):
        self.assertEqual([t.tolist() for t in style_use.turns([0, 0, 0, 1], 2, 'cpu')], [[0, 3], [1, 3], [2, 3]])

    def test_a_set_without_pictures_leaves_its_share_to_the_others(self):
        had = {s: ({1: [0]}, {1: [0]}) for s in style_use.SETS}; had['wanted'] = ({}, {})
        self.assertEqual(style_use.shares(had), {'screens': .35, 'retina': .15, 'forum': .32, 'photos': .18})  # as use-3k was trained
        had['wanted'] = ({1: [0]}, {1: [0]}); self.assertAlmostEqual(sum(style_use.shares(had).values()), 1, 3)

    def test_views_held_as_numbers_are_the_views(self):
        random = np.random.default_rng(4); windows = [{'source': int(s), 'offset': int(o), 'width': 3, 'height': 48} for s, o in zip(random.integers(0, 9, 40), random.integers(0, 1e10, 40))]; held = {}
        for w in windows: held.setdefault(w['source'], []).append([w['offset'], w['width'], w['height']])
        self.assertEqual(list(style_use.Views(windows)), list(held.values()))

    def test_windows_read_in_a_batch_read_as_alone(self):
        class Mean(torch.nn.Module):
            def forward(self, x, sizes): return torch.stack([torch.stack([v[0, :h, :w].mean(), torch.tensor(float(w)/100)]) for v, (h, w) in zip(x, sizes)])
        pixels = np.arange(48*300, dtype=np.int64).astype(np.uint8); readings = [[[0, 40, 48], [100, 200, 48]], [[7, 130, 40]]]
        together = style_use.embed(Mean(), readings, pixels, 'cpu'); alone = torch.cat([style_use.embed(Mean(), [r], pixels, 'cpu') for r in readings])
        torch.testing.assert_close(together, alone); self.assertEqual(style_use.few([1, 2, 3, 4, 5]), [1, 3, 5])


if __name__ == '__main__': unittest.main()
