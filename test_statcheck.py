"""Regression tests for p-value boundaries in running text and JATS."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from statcheck import check_text, check_xml


class PValueBoundaryTests(unittest.TestCase):
    def test_sentence_period_does_not_change_result(self):
        for value in ('.036', '0.036', '1', '1.00', '3.6e-2'):
            with self.subTest(value=value):
                text = 't(28) = 2.20, p = ' + value
                plain, = check_text(text)
                punctuated, = check_text(text + '. Next sentence.')
                for key in ('p_rep', 'consistent', 'gross', 'material', 'anti'):
                    self.assertEqual(punctuated[key], plain[key])

    def test_no_partial_decimals(self):
        for value in ('1.2', '1.01', '.03.4', '0.036.5'):
            with self.subTest(value=value):
                self.assertEqual(check_text('t(28) = 2.20, p = ' + value), [])

    def test_sentence_final_discrepancy_reaches_paper_counts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'article.xml'
            path.write_text('<article><body><p>z = 1.50, <italic>p</italic> = .01.</p></body></article>')
            result = check_xml(path)
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['n_anti_gross'], 1)
        self.assertEqual(result['n_anti_material'], 1)


if __name__ == '__main__':
    unittest.main()
