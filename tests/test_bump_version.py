import pytest

from scripts.bump_version import bump_files, main, parse_version


def test_parse_version_valid_refs():
    # Cover branch refs, full git refs, prerelease suffixes, and plain semver tags.
    # Ensures every supported release naming pattern maps cleanly to a PEP 440 package version.
    assert parse_version("release/v0.2.0-beta") == ("v0.2.0-beta", "0.2.0b1")
    assert parse_version("v0.2.0-beta.2") == ("v0.2.0-beta.2", "0.2.0b2")
    assert parse_version("release/v1.0.0") == ("v1.0.0", "1.0.0")
    assert parse_version("v1.2.3-rc.1") == ("v1.2.3-rc.1", "1.2.3rc1")
    assert parse_version("v0.1.0-alpha") == ("v0.1.0-alpha", "0.1.0a1")
    assert parse_version("v0.1.0.1") == ("v0.1.0.1", "0.1.0.1")
    assert parse_version("refs/heads/release/v0.3.0-beta") == ("v0.3.0-beta", "0.3.0b1")
    assert parse_version("refs/tags/v0.3.0-beta") == ("v0.3.0-beta", "0.3.0b1")


@pytest.mark.parametrize("bad", ["", "main", "release/foo", "v1.0", "v1.0.0;echo hi"])
def test_parse_version_rejects_invalid_refs(bad):
    # Verify non-version refs and shell-metacharacter inputs are rejected early.
    # Prevents malformed release branches from corrupting metadata or workflow outputs.
    with pytest.raises(ValueError):
        parse_version(bad)


def test_bump_files_updates_both_files_and_is_idempotent(tmp_path):
    # Populate temporary pyproject.toml and README.md files matching the repository layout.
    # Verifies first run rewrites only version fields and second run reports changed=False.
    pyproject = tmp_path / "pyproject.toml"
    readme = tmp_path / "README.md"
    pyproject.write_text(
        '[project]\nname = "local-agent"\nversion = "0.1.1b1"\ndescription = "x"\n',
        encoding="utf-8",
    )
    readme.write_text(
        "# Butler (`v0.1.1-beta`)\n\n## Install (latest release — standalone binary, no Python required)\n",
        encoding="utf-8",
    )

    tag, pep440, changed = bump_files(tmp_path, "release/v0.2.0-beta")
    assert (tag, pep440, changed) == ("v0.2.0-beta", "0.2.0b1", True)
    assert pyproject.read_text(encoding="utf-8") == (
        '[project]\nname = "local-agent"\nversion = "0.2.0b1"\ndescription = "x"\n'
    )
    assert readme.read_text(encoding="utf-8") == (
        "# Butler (`v0.2.0-beta`)\n\n## Install (latest release — standalone binary, no Python required)\n"
    )

    assert bump_files(tmp_path, "release/v0.2.0-beta") == ("v0.2.0-beta", "0.2.0b1", False)


def test_bump_files_errors_when_pattern_missing(tmp_path):
    # Guard against silent no-op runs when either target file lacks its expected version header.
    # Fails loudly in CI instead of publishing a release with mismatched file metadata.
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "local-agent"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Butler (`v0.1.1-beta`)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pyproject.toml"):
        bump_files(tmp_path, "v0.2.0-beta")

    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.1.1b1"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Butler\n", encoding="utf-8")
    with pytest.raises(ValueError, match="README.md"):
        bump_files(tmp_path, "v0.2.0-beta")


def test_cli_main_writes_stdout_and_github_output(tmp_path, capsys):
    # Exercise the CLI entrypoint with --root and --github-output against temporary files.
    # Confirms stdout and GITHUB_OUTPUT formatting match what release.yml consumes.
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.1.1b1"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Butler (`v0.1.1-beta`)\n", encoding="utf-8")
    gh_out = tmp_path / "gh_output.txt"

    rc = main(["release/v0.2.0-beta", "--root", str(tmp_path), "--github-output", str(gh_out)])
    assert rc == 0
    expected = "tag=v0.2.0-beta\npep440=0.2.0b1\nchanged=true\n"
    assert capsys.readouterr().out == expected
    assert gh_out.read_text(encoding="utf-8") == expected
