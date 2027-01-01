# Releasing

For maintainers. Start from a commit on `main` where every CI job passed. The
"package" job there has already installed the wheel in an empty environment and
upgraded a database written by 0.1.1.

1. In `CHANGELOG.md`, replace "not yet released" with the date. The version must
   be the same there, in `pyproject.toml` and in `agentmemry/__init__.py`.
2. Read `README.md` once more: it becomes the project page on PyPI, where links
   to other files in the repo do not work.
3. Build from a clean checkout and check the result:

   ```bash
   pip install build twine
   rm -rf dist
   python -m build
   twine check --strict dist/*
   ```

4. Upload it. PyPI does not accept the same version twice, so a mistake needs a
   new version number.

   ```bash
   twine upload dist/*
   ```

5. Tag the same commit, for example `git tag v0.2.0` and
   `git push origin v0.2.0`.
