import unittest

from scripts.uses import uses


class UsesTests(unittest.TestCase):
    def test_a_use_gathers_its_typefaces_once_and_names_its_picture_by_its_address(self):
        row = lambda name, where='https://fontsinuse.com/uses/1/a', channel='Fonts In Use', image='https://x.test/p/Poster.JPEG?v=2': {'channel': channel, 'name': name, 'where': where, 'date': '2026-12-31', 'image': image}
        found = uses([row('Futura'), row('Helvetica'), row('Futura'), row('Inter', channel='Typewolf'), row('Optima', where='https://fontsinuse.com/uses/2/b', image=None), row('Didot', where='https://fontsinuse.com/uses/3/c', image='https://x.test/q.png')])
        self.assertEqual([(u['names'], u['file'][-5:]) for u in found], [(['Futura', 'Helvetica'], '.jpeg'), (['Didot'], found[1]['file'][-5:])])
        self.assertTrue(found[1]['file'].endswith('.png')); self.assertEqual(uses([]), [])


if __name__ == '__main__': unittest.main()
