import unittest

from table import COUNTS, ROOT, render, scores


class TableTests(unittest.TestCase):
    def test_markdown(self):
        self.assertEqual(render(scores(COUNTS)), (ROOT / "README.md").read_text(encoding="utf-8"))
