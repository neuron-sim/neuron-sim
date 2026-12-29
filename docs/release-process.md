# Release process

How neuron_sim is versioned, checked, tagged and published.

## Versions

- Versions follow Semantic Versioning: `MAJOR.MINOR.PATCH`.
- While the major version is 0, the public interface is not frozen:
  - a minor release (`0.3.0` to `0.4.0`) may change or remove public interface;
  - a patch release (`0.3.0` to `0.3.1`) contains fixes only and keeps the interface.
- Pre-releases use the PEP 440 suffixes `a`, `b` and `rc` (for example `0.4.0rc1`).

## One place for the version

- The version lives in one place: `__version__` in `neuron_sim/__init__.py`.
- It is a plain string literal, for example `__version__ = "0.4.0"`. setuptools reads that literal without
  importing the package (`dynamic = ["version"]` and `[tool.setuptools.dynamic]` in `pyproject.toml`).
- `pyproject.toml` has no `version` key. `tools/check_release.py` fails when one is added, or when
  `__version__` is not a literal.
- Only the release commit changes the version.

## Changelog

`CHANGELOG.md` follows the Keep a Changelog format.

- Every change a user can see adds a line under `## [Unreleased]`, in the same commit as the change.
- Lines go under `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed` or `### Security`.
- A line says what changed for the user, in one sentence. It names the public name, option or command.
- Internal changes (refactoring, tests, CI) need no line unless they change what a user sees.
- At release, the release commit renames `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`.
- The next change a user can see starts a new `## [Unreleased]` section above it.

## Release gate

A commit is released only when all of these hold on that exact commit:

1. Static checks pass:
   - `python3 -B tools/check_package.py --strict`
   - `python3 -B tools/build_manifest.py --check`
   - `python3 -B tools/check_release.py --release --words <private word list>`
2. The reference tier of CI is green on every operating system and Python version in
   `ci/workflows/reference.yml`, including the wheel job.
3. The full simulator tier (`simulator` and `compiled` tests) is green: `bash tools/release_run/cpu_full.sh
   --with-simulator` on a CPU machine, or the `simulator` step of `bash tools/release_run/chip_day.sh`.
4. The chip tier is green on a Trainium instance: the `chip` step of `bash tools/release_run/chip_day.sh`. Its
   JSON report and the chip journals (`chip/journals/` of the results folder) are kept for the release notes
   (see `ci/chip.md`).
5. The benchmark table for this commit is ready to attach: `bench/table.md` of the chip day results folder,
   written by `tools/release_run/bench_table.py`. Quote the best eligible rate and the ratio the table gives;
   the peak of a run flagged `BAD_STATE` or with a non-finite environment is not a result, and a ratio the table
   withholds (with its reason) is not published.
6. The wheel is built from this commit, installed in a clean virtual environment without the toolchain, and
   the quick start runs there on the cpu device (`device="cpu"`). The `quickstart` step of
   `bash tools/release_run/cpu_full.sh` does this in a fresh virtual environment, but only in a run with
   neither `--editable` nor `--with-simulator`. With `--with-simulator` the toolchain is installed in that
   environment before the quick start runs, so such a run does not count for this item; the note of its
   `quickstart` row in `steps.tsv` and `summary.md` says so.

`tools/check_release.py --release` adds the checks that hold only for a release commit:

- the first changelog section is `## [X.Y.Z] - YYYY-MM-DD` for the version in `neuron_sim/__init__.py`;
- an `## [Unreleased]` section above it, if any, is empty;
- the `Private :: Do Not Upload` classifier is gone from `pyproject.toml`.

## First runs

The first CPU run and the chip day are one command each:

- `bash tools/release_run/cpu_full.sh` on any Linux machine with Python 3.12 or newer;
- `bash tools/release_run/chip_day.sh` on a Trainium instance.

Both scripts write one results folder with a `summary.md` that is rewritten after every step. The runbook, with
the steps, the knobs and the list of items a run must confirm, is [docs/chip-day.md](chip-day.md).

## The private word list

`tools/check_release.py` fails on machine paths, history wording, secrets and large files. Names that must
not appear in a public release (people, organisations, internal hosts) are not written in the check itself.
They live in a private word list:

- one regular expression per line; `#` starts a comment; blank lines are ignored;
- passed with `--words <file>`, or through the environment variable `NEURON_SIM_RELEASE_WORDS`;
- kept outside the repository and never committed.

## Release commit

The release commit contains only:

- the new `__version__` in `neuron_sim/__init__.py`;
- the changelog section renamed to the version and date;
- once the maintainers have chosen the licence: the new licence text in `LICENSE`, the `license` field in
  `pyproject.toml`, and the removal of the `Private :: Do Not Upload` classifier. These three change only in
  the release commit, and only after that decision. With them, `pyproject.toml` moves to the current licence
  keys: `license = "<SPDX expression>"`, `license-files` under `[project]` (the same four files) instead of
  `[tool.setuptools]`, and the build backend `setuptools>=77` with no upper cap;
- `THIRD_PARTY_NOTICES.md` regenerated with `python3 -B tools/check_release.py --write-notices`, when it is out
  of date.

## Tags

- Every release has an annotated tag `vX.Y.Z` on the release commit, for example `v0.4.0`.
- The tag message is the changelog section of that version, without the `## [X.Y.Z] - date` heading.
- A tag is never moved or deleted. A broken release is fixed by a new patch release.

```bash
git tag -a v0.4.0 -F <file holding the changelog section>
```

## Release notes

The release notes are the tag message, plus:

- the verified matrix: which devices, operating systems and Python versions passed the gate;
- the chip tier JSON report;
- the benchmark table.

## Publishing

- Nothing is pushed, tagged on the remote or uploaded without the maintainers' explicit approval of that
  release.
- What is published: a source distribution and a wheel, both built from the tagged commit.
- The publishing workflow is `ci/workflows/publish.yml`. Like the rest of `ci/`, it is not active
  (`ci/README.md` says how to enable it). It runs when a `vX.Y.Z` tag is pushed:
  1. It checks that the tag equals `v` followed by `__version__` in `neuron_sim/__init__.py`, read as text.
  2. It runs `tools/check_release.py --release`.
  3. It builds the source distribution and the wheel.
  4. It uploads them with trusted publishing, so no upload token is stored anywhere. The upload job runs in
     the protected environment `pypi`, which needs a reviewer's approval before it starts.
- Trusted publishing needs two settings outside the repository: the package index must list this repository,
  `publish.yml` and the environment `pypi` as a trusted publisher, and the repository must have the
  environment `pypi` with a required reviewer.
- After the upload, install the published wheel in a clean environment and run the quick start on the cpu
  device (`device="cpu"`).
