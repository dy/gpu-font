import re
import unittest

from scripts.corpus import ROOT
from scripts.web_seen import SEEN, plain, script_of, share
from train import style_screens


class WebSeen(unittest.TestCase):
    def test_share_counts_letters_read_in_order_whatever_their_case_or_accents(self):
        self.assertEqual(share('Contribuições', 'CONTRIBUICOES'), 1)
        self.assertEqual(share('Get started now', 'started now →'), 10/13)
        self.assertEqual(share('Serendah', 'MEOI'), 0)  # one letter in common is chance, not a line half read
        self.assertEqual(share('بزرگنمایی', 'بزرگنمايي'), 1)  # Persian letters under Arabic codes
        self.assertEqual(share('14', '14'), 1)
        self.assertIsNone(share('→', 'anything'))

    def test_a_line_goes_by_the_script_of_half_its_letters(self):
        self.assertEqual([script_of(t) for t in ('Log in', '4,99 €', 'Войти', '模倣品', 'ログイン', '카테고리', 'عناوین')], ['Latn', 'Latn', 'Cyrl', 'Hani', 'Kana', 'Hang', 'Arab'])
        self.assertIsNone(script_of('Ελληνικά')); self.assertIsNone(script_of('→'))
        self.assertEqual(plain('ÉTÉ 2026!'), 'ete2026')

    def test_one_threshold_for_the_benchmark_the_learned_rows_and_training(self):
        js = float(re.search(r'export const SEEN = ([\d.]+)', (ROOT/'scripts/screens.mjs').read_text()).group(1))
        self.assertEqual((SEEN, style_screens.SEEN), (js, js))
        looks = [{'image': 'a', 'seen': .9}, {'image': 'b', 'seen': .5}, {'image': 'c', 'seen': None}]
        self.assertEqual([r['image'] for r in style_screens.shown([{'image': i} for i in 'abcd'], looks)], ['a', 'c', 'd'])


if __name__ == '__main__': unittest.main()
