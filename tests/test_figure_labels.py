"""Check that figure scripts draw no label the glossary has replaced."""

import ast
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "glossary.md"
FIGURE_SCRIPTS = ROOT / "docs" / "manuscript" / "figure-sources"


def replaced_labels(glossary_text):
    """The earlier labels in the first column of the glossary's Replaced labels table."""
    parts = glossary_text.split("\n## Replaced labels\n", 1)
    if len(parts) != 2:
        raise ValueError("The glossary has no Replaced labels section.")
    labels = []
    for line in parts[1].splitlines():
        if line.startswith("## "):
            break
        if not line.startswith("|"):
            continue
        first = line.strip().strip("|").split("|")[0].strip()
        if not first or first == "Earlier label" or set(first) <= set("-: "):
            continue
        labels.extend(label.strip() for label in first.split(";") if label.strip())
    return labels


def drawn_labels(source, labels):
    """(line, label) for every replaced label inside a string a script can draw.

    Docstrings and comments describe the script and are not drawn, so they are skipped.
    """
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    patterns = [(label, re.compile(r"(?<![A-Za-z])" + re.escape(label) + r"(?![A-Za-z])", re.IGNORECASE))
                for label in labels]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            found.extend((node.lineno, label) for label, pattern in patterns if pattern.search(node.value))
    return sorted(found)


class FigureLabelTests(unittest.TestCase):
    def setUp(self):
        self.labels = replaced_labels(GLOSSARY.read_text(encoding="utf-8"))

    def test_glossary_table_is_readable(self):
        self.assertIn("gated head", self.labels)
        self.assertIn("best single", self.labels)
        self.assertNotIn("Earlier label", self.labels)

    def test_scan_finds_a_drawn_label_and_skips_docstrings(self):
        source = (
            '"""Draws the gated head beside the best single encoder."""\n'
            "def draw(ax):\n"
            '    """The gated MIL weights."""\n'
            '    ax.set_title("Gated MIL against concatenation")\n'
            '    ax.legend(["MIL gated", f"best single: {1}"])\n'
        )
        self.assertEqual(drawn_labels(source, self.labels), [(4, "gated MIL"), (5, "best single")])
        self.assertEqual(drawn_labels('label = "tail gated headroom"\n', ["gated head"]), [])

    def test_figure_scripts_draw_no_replaced_label(self):
        scripts = sorted(FIGURE_SCRIPTS.glob("make_*.py"))
        self.assertTrue(scripts)
        for script in scripts:
            with self.subTest(script=script.name):
                found = drawn_labels(script.read_text(encoding="utf-8"), self.labels)
                self.assertEqual(found, [], "Use the glossary's current term; see glossary.md#replaced-labels.")


if __name__ == "__main__":
    unittest.main()
