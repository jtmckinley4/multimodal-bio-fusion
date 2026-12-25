"""Helpers for presenting shared code inside notebooks."""

from __future__ import annotations

import inspect
from html import escape
from pathlib import Path
from textwrap import dedent
from urllib.parse import quote


def show_source(*objects, full=True):
    """Display shared_code functions/classes as Python source, or compact source links.

    full=True preserves the original source-block display. With full=False, links
    are relative to a notebook in a stage folder (Code/stage1/, Code/stage3/,
    Code/stage4/) and use #L anchors for source line numbers;
    jumping to those lines depends on the notebook viewer. Compact mode requires
    readable Python source inside this shared_code package and raises for unsupported
    objects or sources rather than displaying a misleading link.
    """
    from IPython.display import Markdown, display

    if full:
        blocks = [f"```python\n{inspect.getsource(o).rstrip()}\n```" for o in objects]
        text = "\n\n".join(blocks)
    else:
        package_dir = Path(__file__).resolve().parent
        links = []
        for obj in objects:
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                raise TypeError("Compact source links require functions or classes from shared_code.")
            try:
                source = inspect.unwrap(obj)
                path = Path(inspect.getsourcefile(source)).resolve()
                relative = path.relative_to(package_dir)
                _, line = inspect.getsourcelines(source)
            except (OSError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Cannot link {obj.__qualname__}: source must be a readable file in shared_code."
                ) from error
            name = f"{obj.__module__.removeprefix('shared_code.')}.{obj.__qualname__}"
            links.append(f"[`{name}` (line {line})](../shared_code/{quote(relative.as_posix())}#L{line})")
        text = "Implementation: " + ", ".join(links) if links else ""
    display(Markdown(text))


def show_code(title, *sections, full=False):
    """Display folded repository source in a Code/stage* notebook.

    Pass functions, classes or (object, first prefix, last prefix) excerpts.
    Prefixes match stripped lines inclusively. Full mode shows each complete
    definition once. Reading source never calls the displayed functions.
    """
    from IPython.display import HTML, display

    if full:
        functions = [s[0] if isinstance(s, tuple) else s for s in sections]
        return show_source(*dict.fromkeys(functions))

    parts = []
    for section in sections:
        obj, start, stop = section if isinstance(section, tuple) else (section, None, None)
        obj = inspect.unwrap(obj)
        lines, line = inspect.getsourcelines(obj)
        path = Path(inspect.getfile(obj)).resolve().relative_to(Path(__file__).resolve().parents[2])
        if start is not None:
            # Fail visibly if a refactor invalidates an excerpt boundary.
            first, = [i for i, text in enumerate(lines) if text.strip().startswith(start)]
            last, = [i for i, text in enumerate(lines) if i >= first and text.strip().startswith(stop)]
            lines = lines[first:last + 1]
            line += first
        label = f"{path.name} · {obj.__qualname__} · lines {line}–{line + len(lines) - 1}"
        parts.append(f'<a href="../../{quote(path.as_posix())}#L{line}">{escape(label)}</a>'
                     f'<pre><code>{escape(dedent("".join(lines)).rstrip())}</code></pre>')
    display(HTML(f"<details><summary>{escape(title)}</summary>{''.join(parts)}</details>"))
