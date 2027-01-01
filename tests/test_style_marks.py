import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from train.style import Heads, Setup, losses
from train.style_marks import DIGITS, MARKS, SCRIPT, drawn, lines
from tests.test_style_pictures import setup_of


class Font:
    """A stand-in for a sized font: each character's box and pixels."""
    def __init__(self, glyphs): self.glyphs = glyphs
    def getbbox(self, c): return (0, 0, len(self.glyphs[c]), 1 if self.glyphs[c] else 0)
    def getmask(self, c): return self.glyphs[c]


class MarksTests(unittest.TestCase):
    def plan(self, **options):
        pools = {'a': {'Latn': 'abc', SCRIPT: '0123&?!@'}, 'b': {'Latn': 'abc', SCRIPT: '0123&?!@'}, 'c': {'Latn': 'abc'}}
        setup = SimpleNamespace(by_family={'a': [0], 'b': [1], 'c': [2]}, neighbours=np.array([[1], [0], [0]]), train=[10, 11, 12], faces={10: {'family': 'a'}, 11: {'family': 'b'}, 12: {'family': 'c'}}, pools=pools)
        return Setup.plan(setup, 7, faces=256, **options)()

    def test_a_face_shows_its_letters_first_and_at_the_given_rate_its_marks_second(self):
        for options in ({}, {'pairs': True}, {'pairs': True, 'matched': True}):
            specs = self.plan(marks=.5, **options); firsts, seconds = specs[::2], specs[1::2]
            self.assertTrue(all(s[1] == 'Latn' for s in firsts)); self.assertTrue(all(s[1] == 'Latn' for s in specs if s[0] == 12))  # a face without marks draws none
            able = [s[1] == SCRIPT for s in seconds if s[0] != 12]; rate = sum(able)/len(able)
            self.assertTrue((.3 if options.get('matched') else .4) < rate < .6, (options, rate))  # matched to a face without marks, a face shows none
        for k in range(0, len(specs), 4):  # look-alikes share the marks too, or neither draws them
            self.assertEqual([s[1:] for s in specs[k:k + 2]], [s[1:] for s in specs[k + 2:k + 4]])

    def test_no_marks_leaves_the_plan_to_letters(self):
        self.assertEqual({s[1] for s in self.plan(pairs=True)}, {'Latn'})

    def test_marks_follow_no_teacher_but_teach_identity(self):
        setup = setup_of(); heads = Heads(['Latn'], ['x'], 16); e = torch.eye(16)[[0]]; follow = torch.eye(16)[[5]]
        parts = losses(e, heads, torch.eye(4, 16), setup, [{'face': 0, 'script': SCRIPT}], 'cpu', follow=follow)[1]
        self.assertEqual(float(parts['distill']), 0); self.assertEqual(float(parts['script']), 0); self.assertGreater(float(parts['identity']), 0)

    def test_only_shapes_a_font_draws_itself_count(self):
        self.assertEqual(drawn(Font({'1': b'\1\0', '2': b'\0\1', '&': b'\1\1', '?': b'\1\1', '!': b'', '@': b'\0\0'}), '12&?!@'), '12')  # one box for two marks, no box, a box without ink

    def test_digits_and_marks_are_read_apart(self):
        got = dict(lines(DIGITS + MARKS, random.Random(1))); self.assertTrue(set(got['digits']) <= set(DIGITS)); self.assertTrue(set(got['marks']) <= set(MARKS)); self.assertEqual({len(set(v)) for v in got.values()}, {8})
        self.assertEqual(lines('0123&?!@', random.Random(1)), [])


if __name__ == '__main__': unittest.main()
