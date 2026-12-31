"""Checks that a release tag, the version and the changelog agree.

    python3 .github/release/check.py v0.1.1

A tag with a suffix, such as v0.1.1-rc.1, is a trial and needs no entry in the changelog.
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]


def problem(tag, version, changelog):
    """Returns what is wrong with releasing `version` as `tag`, or None if nothing is."""
    if tag != f"v{version}":
        return f"the tag is {tag}, but Cargo.toml has {version}; change one of them"
    if "-" in version:
        return None
    sections = re.split(r"^## \[", changelog, flags=re.MULTILINE)[1:]
    if any(section.startswith("Unreleased]") and "\n- " in section for section in sections):
        return f'CHANGELOG.md still has changes under "Unreleased"; move them to {version}'
    releases = [
        (match[1], section)
        for section in sections
        if (match := re.match(r"(\d+\.\d+\.\d+)\] \(\d{4}-\d\d-\d\d\)\n", section))
    ]
    if not releases or releases[0][0] != version:
        return f"the newest release in CHANGELOG.md is not {version}; move its changes there"
    if len(releases) > 1 and "\n- **Breaking.**" in releases[0][1]:
        previous = releases[1][0]
        if version.split(".")[:2] == previous.split(".")[:2]:
            return f"{version} has breaking changes since {previous}; raise the middle number"
    return None


if __name__ == "__main__":
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
    found = problem(
        sys.argv[1],
        manifest["workspace"]["package"]["version"],
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
    )
    if found:
        sys.exit(f"error: {found}")
