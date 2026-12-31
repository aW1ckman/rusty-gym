import ast
import re

import pytest
from conftest import ROOT
from rusty_gym import environments
from rusty_gym.numba import Environment, check_environment

EXAMPLE_COUNTS = {
    "README.md": 4,
    "docs/guide.md": 8,
    "docs/environments.md": 1,
    "docs/python-environments.md": 3,
    "docs/rust-environments.md": 0,
    "docs/server.md": 0,
}
EXAMPLES = [
    (path, code)
    for path in EXAMPLE_COUNTS
    for code in re.findall(
        r"^```python\n(.*?)^```",
        (ROOT / path).read_text(encoding="utf-8"),
        flags=re.DOTALL | re.MULTILINE,
    )
]


def test_documents_have_examples():
    paths = [path for path, _ in EXAMPLES]
    assert {path: paths.count(path) for path in EXAMPLE_COUNTS} == EXAMPLE_COUNTS


@pytest.mark.parametrize("path, code", EXAMPLES)
def test_examples_run(path, code):
    namespace: dict = {}
    exec(code, namespace)
    for value in namespace.values():
        if isinstance(value, Environment):
            check_environment(value)


def documented_defaults(env):
    text = (ROOT / "docs/environments.md").read_text(encoding="utf-8")
    section = text.split(f"\n## {env}\n")[1].split("\n## ")[0]
    rows = re.findall(r"^\| `(\w+)` \| `([^`]+)` \|", section, flags=re.MULTILINE)
    return {name: ast.literal_eval(default) for name, default in rows}


@pytest.mark.parametrize("env", environments())
def test_documented_settings_match(env):
    defaults = environments()[env].settings
    documented = documented_defaults(env)
    assert documented.keys() == defaults.keys()
    for name, default in defaults.items():
        # The document rounds some defaults to a few digits.
        assert documented[name] == pytest.approx(default, rel=1e-3), name
