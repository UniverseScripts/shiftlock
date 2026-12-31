# Releasing

Releases go to PyPI through `.github/workflows/release.yml`, using Trusted Publishing (no API
tokens) with build attestations. Publishing a GitHub Release starts it.

## One-time setup

1. In GitHub, go to Settings > Environments and create `testpypi` and `pypi`. On `pypi`, add a
   required reviewer and allow deployments only from tags matching `v*`.
2. Add a trusted publisher on [pypi.org](https://pypi.org/manage/account/publishing/) and on
   [test.pypi.org](https://test.pypi.org/manage/account/publishing/):
   - project `shiftlock`, owner `UniverseScripts`, repository `shiftlock`;
   - workflow `release.yml`;
   - environment `pypi` or `testpypi`.

## Each release

1. On a branch, then merge it to `main`:
   - refresh the shutdown dates with `uv run python scripts/update_retirements.py` and read the diff;
   - set the new version with `uv version <x.y.z>`.
2. Create a GitHub Release with tag `v<x.y.z>` on `main`.
3. The workflow then:
   - checks that the tag matches the version;
   - builds the package;
   - smoke-tests the wheel;
   - uploads it to TestPyPI.
4. Check https://test.pypi.org/p/shiftlock, then approve the `pypi` job.
5. Confirm it installs: `uv tool install shiftlock`, then run `shiftlock --help`.

A published version can't be replaced. If a release is broken, yank it on PyPI and release a new
version.
