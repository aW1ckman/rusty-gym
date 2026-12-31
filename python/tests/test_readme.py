import re

import pytest
from conftest import ROOT

EXAMPLES = [
    (path, code)
    for path in ("README.md", "docs/guide.md")
    for code in re.findall(
        r"^```python\n(.*?)^```",
        (ROOT / path).read_text(encoding="utf-8"),
        flags=re.DOTALL | re.MULTILINE,
    )
]


def test_documents_have_examples():
    assert [path for path, _ in EXAMPLES] == ["README.md"] * 4 + ["docs/guide.md"] * 6


@pytest.mark.parametrize("path, code", EXAMPLES)
def test_examples_run(path, code):
    exec(code, {})
