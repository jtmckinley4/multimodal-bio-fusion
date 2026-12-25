"""Check source displays without calling the displayed research functions."""

import ast
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch
from urllib.parse import quote, unquote


REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "Code"
sys.path.insert(0, str(CODE))

# Preserve the notebook environment's NumPy-before-PyTorch import order on Windows.
import numpy as np  # noqa: F401, E402
from shared_code import embeddings, encoders, sequences  # noqa: E402
from shared_code.notebook import show_code, show_source  # noqa: E402


def _outside_package():
    raise AssertionError("Source-display targets must not execute.")


def _definition(path, qualified_name):
    """Find a named definition and its first decorator directly in the source."""
    text = path.read_text(encoding="utf-8")
    body = ast.parse(text, filename=str(path)).body
    for name in qualified_name.split("."):
        matches = [node for node in body if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and node.name == name]
        if len(matches) != 1:
            raise AssertionError(f"Expected one definition of {qualified_name} in {path}.")
        node = matches[0]
        body = node.body
    start = min([node.lineno] + [item.lineno for item in node.decorator_list])
    source = "\n".join(text.splitlines()[start - 1:node.end_lineno])
    return start, source


def _markdown(value):
    return "".join(value) if isinstance(value, list) else value


def _notebook_cells(name):
    return json.loads((CODE / "stage1" / name).read_text(encoding="utf-8"))["cells"]


def _source_calls(tree):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "show_source"]


class SourceDisplayTests(unittest.TestCase):
    # These cover an ordinary function, a decorated function, and a decorated class.
    targets = (sequences.gc_content, embeddings.embed, encoders.Encoder)

    def capture(self, *objects, **options):
        with patch("IPython.display.display") as display:
            show_source(*objects, **options)
        display.assert_called_once()
        return display.call_args.args[0].data

    def expected_full(self):
        blocks = []
        for obj in self.targets:
            path = CODE.joinpath(*obj.__module__.split(".")).with_suffix(".py")
            _, source = _definition(path, obj.__qualname__)
            blocks.append(f"```python\n{source}\n```")
        return "\n\n".join(blocks)

    def test_full_source_is_the_default(self):
        self.assertEqual(self.capture(*self.targets), self.expected_full())

    def test_folded_excerpt_links_to_first_included_line(self):
        with patch("IPython.display.display") as display:
            show_code("A < B", (show_source, "if full:", "if full:"))
        html = display.call_args.args[0].data
        line = (CODE / "shared_code/notebook.py").read_text(encoding="utf-8").splitlines().index("    if full:") + 1
        self.assertIn("<details><summary>A &lt; B</summary>", html)
        self.assertIn(f'../../Code/shared_code/notebook.py#L{line}"', html)
        self.assertIn("<code>if full:</code>", html)

    def test_full_view_shows_repeated_definition_once(self):
        with patch("IPython.display.display") as display:
            show_code("Full", *self.targets, self.targets[0], full=True)
        self.assertEqual(display.call_args.args[0].data, self.expected_full())

    def test_explicit_full_source(self):
        self.assertEqual(self.capture(*self.targets, full=True), self.expected_full())

    def test_compact_links_name_the_definition_and_first_decorator(self):
        links = []
        for obj in self.targets:
            path = CODE.joinpath(*obj.__module__.split(".")).with_suffix(".py")
            line, _ = _definition(path, obj.__qualname__)
            name = f"{obj.__module__.removeprefix('shared_code.')}.{obj.__qualname__}"
            url = "../" + quote(path.relative_to(CODE).as_posix())
            links.append(f"[`{name}` (line {line})]({url}#L{line})")
        self.assertEqual(self.capture(*self.targets, full=False),
                         "Implementation: " + ", ".join(links))

    def test_unsupported_compact_sources_fail_without_display(self):
        namespace = {}
        exec(compile("def missing_source():\n    pass\n", "<missing-source>", "exec"), namespace)
        cases = ((len, TypeError), (object(), TypeError),
                 (_outside_package, ValueError), (namespace["missing_source"], ValueError))
        for obj, error in cases:
            with self.subTest(source=repr(obj)), patch("IPython.display.display") as display:
                with self.assertRaises(error):
                    show_source(obj, full=False)
                display.assert_not_called()


class SavedSourceLinkTests(unittest.TestCase):
    def test_gtex_saved_compact_links_identify_the_displayed_definitions(self):
        pattern = re.compile(r"\[`([^`]+)` \(line (\d+)\)\]\(([^)]+)#L(\d+)\)")
        checked = 0
        for index, cell in enumerate(_notebook_cells("Stage1_gtex.ipynb")):
            if cell["cell_type"] != "code":
                continue
            calls = _source_calls(ast.parse(_markdown(cell["source"])))
            if not calls:
                continue
            with self.subTest(cell=index):
                expected_names = [ast.unparse(arg).removeprefix("shared_code.")
                                  for call in calls for arg in call.args]
                saved = [_markdown(output.get("data", {}).get("text/markdown", ""))
                         for output in cell.get("outputs", [])]
                compact = [text for text in saved if text.startswith("Implementation: ")]
                self.assertTrue(compact, "Refresh this cell's compact source display.")
                links = [match for text in compact for match in pattern.findall(text)]
                self.assertEqual([link[0] for link in links], expected_names)
                for name, label_line, url, anchor_line in links:
                    path = (CODE / "stage1" / unquote(url)).resolve()
                    self.assertTrue(path.is_relative_to((CODE / "shared_code").resolve()))
                    module = ".".join(path.relative_to(CODE / "shared_code").with_suffix("").parts)
                    self.assertTrue(name.startswith(module + "."), f"Wrong source file for {name}.")
                    line, _ = _definition(path, name[len(module) + 1:])
                    self.assertEqual(int(label_line), line, f"Stale source label for {name}.")
                    self.assertEqual(int(anchor_line), line, f"Stale source anchor for {name}.")
                checked += len(links)
        self.assertGreater(checked, 0, "No source links checked in Stage1_gtex.ipynb.")

    def test_stability_implementation_display_is_one_opt_in_cell(self):
        trees = [ast.parse(_markdown(cell["source"]))
                 for cell in _notebook_cells("Stage1_stability.ipynb") if cell["cell_type"] == "code"]
        settings = [node for tree in trees for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "SHOW_IMPLEMENTATION"
                            for target in node.targets)]
        self.assertEqual(len(settings), 1)
        self.assertIs(ast.literal_eval(settings[0].value), False)
        displays = [tree for tree in trees if _source_calls(tree)]
        self.assertEqual(len(displays), 1)
        self.assertEqual(len(displays[0].body), 1)
        guard = displays[0].body[0]
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(ast.unparse(guard.test), "SHOW_IMPLEMENTATION")
        self.assertFalse(guard.orelse)
        self.assertEqual(len(_source_calls(guard)), 1)

    def test_stability_markdown_links_reach_shared_definitions(self):
        pattern = re.compile(r"\((\.\./shared_code/[^)]+\.py)#L(\d+)\)")
        links = [link for cell in _notebook_cells("Stage1_stability.ipynb")
                 if cell["cell_type"] == "markdown" for link in pattern.findall(_markdown(cell["source"]))]
        self.assertTrue(links, "No direct source links found in Stage1_stability.ipynb.")
        for url, anchor in links:
            with self.subTest(url=url, anchor=anchor):
                path = (CODE / "stage1" / unquote(url)).resolve()
                self.assertTrue(path.is_relative_to((CODE / "shared_code").resolve()))
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                definition_lines = {
                    min([node.lineno, *(item.lineno for item in node.decorator_list)])
                    for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
                self.assertIn(int(anchor), definition_lines, "Link must identify a source definition.")


if __name__ == "__main__":
    unittest.main()
