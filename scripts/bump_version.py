"""Synchronize package and README versions from a release branch or tag name."""
import argparse
import re
from pathlib import Path

_VERSION_RE = re.compile(
    r"^v(?P<core>\d+\.\d+\.\d+(?:\.\d+)?)(?:-(?P<pre>alpha|beta|rc)(?:\.?(?P<num>\d+))?)?$"
)
_PRE_MAP = {"alpha": "a", "beta": "b", "rc": "rc"}
_PYPROJECT_RE = re.compile(r'^(version\s*=\s*)"[^"]*"', re.MULTILINE)
_README_RE = re.compile(r"^(# Butler \()`v[^`]+`(\))$", re.MULTILINE)


def parse_version(ref: str) -> tuple[str, str]:
    """Validate a release branch/tag name and return `(tag, pep440_version)`."""
    # Strip git ref prefixes so both `release/vX.Y.Z` branches and `vX.Y.Z` tags resolve uniformly.
    # Rejecting non-matching strings prevents malformed version metadata or unsafe shell values.
    cleaned = ref.strip()
    for prefix in ("refs/heads/", "refs/tags/", "release/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    m = _VERSION_RE.fullmatch(cleaned)
    if not m:
        raise ValueError(f"invalid release version ref: {ref!r}")
    pep440 = m.group("core")
    if pre := m.group("pre"):
        pep440 += f"{_PRE_MAP[pre]}{m.group('num') or '1'}"
    return cleaned, pep440


def _replace_once(text: str, pattern: re.Pattern[str], replacement: str, label: str) -> str:
    # Ensure the expected version line exists before substituting so silent no-op drift fails loudly.
    # Using a callable replacement avoids regex backreference interpretation on the new version text.
    if not pattern.search(text):
        raise ValueError(f"could not find version pattern in {label}")
    return pattern.sub(lambda _: replacement, text, count=1)


def bump_files(root: Path, ref: str) -> tuple[str, str, bool]:
    """Update `pyproject.toml` and `README.md` under `root` to match `ref`."""
    # Parse once and apply regex replacements to both tracked metadata files in memory before writing.
    # Only files whose content actually changed are rewritten, keeping repeated runs idempotent.
    tag, pep440 = parse_version(ref)
    pyproject = root / "pyproject.toml"
    readme = root / "README.md"

    new_pyproject = _replace_once(
        pyproject.read_text(encoding="utf-8"),
        _PYPROJECT_RE,
        f'version = "{pep440}"',
        "pyproject.toml",
    )
    new_readme = _replace_once(
        readme.read_text(encoding="utf-8"),
        _README_RE,
        f"# Butler (`{tag}`)",
        "README.md",
    )

    changed = False
    for path, updated in ((pyproject, new_pyproject), (readme, new_readme)):
        if path.read_text(encoding="utf-8") != updated:
            path.write_text(updated, encoding="utf-8")
            changed = True
    return tag, pep440, changed


def main(argv: list[str] | None = None) -> int:
    # Expose a stdlib CLI so GitHub Actions can bump versions without extra third-party tooling.
    # Emits `tag`, `pep440`, and `changed` key-value lines to stdout and optionally to `--github-output`.
    p = argparse.ArgumentParser(description="Update pyproject.toml and README.md from a release ref")
    p.add_argument("ref", help="Release branch or tag name (e.g. release/v0.2.0-beta or v0.2.0-beta)")
    p.add_argument("--root", type=Path, default=Path("."), help="Repository root containing pyproject.toml and README.md")
    p.add_argument("--github-output", type=Path, default=None, help="Optional file path to append GitHub Actions outputs")
    args = p.parse_args(argv)

    tag, pep440, changed = bump_files(args.root, args.ref)
    lines = [f"tag={tag}", f"pep440={pep440}", f"changed={'true' if changed else 'false'}"]
    output = "\n".join(lines) + "\n"
    print(output, end="")
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
