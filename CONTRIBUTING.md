# Contributing to torchada

Thank you for your interest in contributing to torchada! This guide will help you get started.

- [Development Setup](#development-setup)
- [Code Style](#code-style)
- [Running Tests](#running-tests)
- [Pull Request Requirements](#pull-request-requirements) — read this before you open a PR
- [Version Bumps](#version-bumps) — every PR ends with its own bump commit
- [Adding New Patches](#adding-new-patches)
- [Critical Constraints](#critical-constraints)
- [Review Comments](#review-comments) — resolve the threads you addressed
- [Submitting Changes](#submitting-changes)

## Development Setup

### 1. Clone and Install

```bash
git clone https://github.com/MooreThreads/torchada.git
cd torchada
pip install -e ".[dev]"
```

Python 3.8 or newer is required (`requires-python = ">=3.8"` in `pyproject.toml`).

### 2. Set Up Pre-commit Hooks

We use [pre-commit](https://pre-commit.com/) to automatically check and format code before each commit.

```bash
# Install the hooks (one-time setup). They rewrite staged files, so an agent
# working in someone else's checkout should get the owner's approval first.
pre-commit install

# (Optional) Run hooks against all files to verify setup
pre-commit run --all-files
```

Once installed, the hooks run automatically on `git commit`. They will:

- **Format** code with [black](https://github.com/psf/black) (line-length 100)
- **Sort imports** with [isort](https://github.com/PyCQA/isort) (black profile)
- **Lint** with [ruff](https://github.com/astral-sh/ruff) (unused imports F401, undefined names F821)
- **Check** for common issues (trailing whitespace, YAML/TOML syntax, merge conflicts, debug statements, large files, private keys, and `no-commit-to-branch` — `main` cannot be committed to directly)
- **Spell-check** with [codespell](https://github.com/codespell-project/codespell)

If a hook modifies files (e.g., reformatting), the commit will be aborted. Simply `git add` the changes and commit again. Do not pass `--no-verify`.

### 3. Manual Hook Usage

```bash
# Run all hooks on all files
pre-commit run --all-files

# Run a specific hook
pre-commit run black --all-files
pre-commit run isort --all-files

# Run hooks only on staged files (same as what happens on commit)
pre-commit run

# Update hook versions
pre-commit autoupdate
```

## Code Style

- **Formatter**: black with line-length 100
- **Import sorting**: isort with black profile
- **Python version**: >=3.8

These are enforced automatically by pre-commit hooks. You can also run them manually:

```bash
isort src/ tests/ && black src/ tests/
```

When formatting inside a Docker container, restore ownership so files remain editable on the host:

```bash
docker exec -w /ws <container> bash -c "isort src/ tests/ && black src/ tests/ && chown -R 1000:1000 src/ tests/"
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test class
pytest tests/test_cuda_patching.py::TestLibraryImpl -v

# Run with short traceback
pytest tests/ --tb=short

# Version metadata checks only (no GPU required)
pytest tests/test_platform.py -q
```

### Test Markers

- `@pytest.mark.musa` — Requires MUSA platform
- `@pytest.mark.cuda` — Requires CUDA platform
- `@pytest.mark.gpu` — Requires any GPU
- `@pytest.mark.slow` — Slow tests

Tests are grouped one module per feature area (`test_mappings.py`, `test_cpp_extension.py`,
`test_device_strings.py`, `test_graph_rotation.py`, `test_triton_patching.py`, ...). Add a
case to the module that owns the area rather than a new catch-all file.

### Docker Testing

Run the suite in the container that belongs to your own task or GPU lease, never in
one you did not create:

```bash
docker exec -w /ws <your-container> python -m pytest tests/ --tb=short
```

The MUSA development host still carries older `yeahdongcn*` containers from earlier
sessions; treat them as someone else's — do not run tests in them, rewrite their
files, or clean them up. Any environment carrying the `torch_musa` version you gate
against is a valid target.

When a change touches a `torch_musa` version gate, validate both sides of the bound.

## Pull Request Requirements

**Every pull request that changes code, tests, or packaged data must contain at least
two commits:**

1. **The work** — one or more commits that contain the actual change (feature, fix,
   tests). Split it logically if that makes review easier.
2. **The version bump** — a final, separate commit that only raises the version,
   with the message:

   ```
   chore: bump torchada to 0.1.103
   ```

   (substitute the version you are releasing).

A pull request that folds the version bump into the functional commit, or that bumps
only some of the files that carry the version, will be sent back for a redo. If you are
an AI agent, `AGENTS.md` states the same rule together with the rest of the repository
conventions.

### Documentation-only pull requests are exempt

A diff that touches nothing but Markdown, the issue/PR templates, and the checked-in
benchmark row — `README.md`, `README_CN.md`, `AGENTS.md`, `CONTRIBUTING.md`, `docs/*.md`,
`examples/*.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/`,
`benchmarks/benchmark_history.json` — is a **documentation-only** PR. None of it ships
(`packages.find` is scoped to `src/`), so realigning it is not a release. It carries **no bump commit** and **does not change the
version**: the bump marks what ships, and a docs-only change ships nothing. It may still
be several `docs: ...` commits — a refresh, a correction, a template — normally squashed
into a single entry when merged.

The exemption ends the moment the same PR also touches source, tests, `pyproject.toml`,
a bundled tuning config, or a workflow under `.github/workflows/` — workflows are
automation, not documentation. Mixed PRs are normal PRs and need both commits, so keep
a doc fix and a code fix in separate pull requests if you can.

### Why the split is required

The two commits have completely different review criteria. The work commit needs a
careful read of behavior, tests, and compatibility gates; the bump commit is a
mechanical `replace all` that must be verified by a search, not by judgment. Keeping
them apart means a reviewer can see the semantics of the change without a version
diff mixed in, and a release can be reconstructed from `git log` alone.

### The bump must replace **all** carriers

Never upgrade "the ones you remember". The version string lives in seven tracked
files — `<version>` below is the value currently in `pyproject.toml` — and two tests
cover three of them:

| File | Expression |
|---|---|
| `pyproject.toml` | `version = "<version>"` |
| `src/torchada/__init__.py` | `__version__ = "<version>"` |
| `src/torchada/csrc/ops.h` | `constexpr const char* VERSION = "<version>";` |
| `tests/test_platform.py` | `assert version == "<version>"` (`test_get_version`) |
| `examples/extension_setup.py` | `version="<version>"` |
| `README.md` | `torchada>=<version>` |
| `README_CN.md` | `torchada>=<version>` |

This document and `AGENTS.md` deliberately use `<version>` placeholders: they are not
version carriers, so a bump must not rewrite them.

`test_get_version` and `test_project_version_matches_runtime_version` will fail on a
partial bump, but they only cover `pyproject.toml`, `__init__.py`, and the test
itself. A missed `ops.h`, `README.md`, or `examples/extension_setup.py` passes CI and
ships a package whose C++ extension and documentation report a different version than
the wheel. That is why the checklist is `git grep`, not memory.

## Version Bumps

### Versioning scheme

`MAJOR.MINOR.PATCH` with the current line at `0.1.N`. Every PR that changes code,
tests, or packaged data and merges to `main` raises `N` by exactly one
(`0.1.103` -> `0.1.104`). Do not skip numbers, do not reuse a number, and do not leave
a merged PR without a bump — except a documentation-only PR, which ships nothing and
therefore does not bump.

### Procedure

```bash
OLD=0.1.103
NEW=0.1.104

# 1. Finish and commit the work first
git add src/torchada/_patch.py tests/test_thing.py
git commit -m "fix(_patch): ..."

# 2. Raise every carrier in one sweep
sed -i "s/${OLD//./\\.}/$NEW/g" \
  pyproject.toml \
  src/torchada/__init__.py \
  src/torchada/csrc/ops.h \
  tests/test_platform.py \
  examples/extension_setup.py \
  README.md \
  README_CN.md

# 2b. Relabel the newest benchmark-history row: new "version", same numbers.
#     Read the row's current value rather than assuming it equals $OLD; the last
#     entry of "results" is the newest because --save appends. Skip if no row yet.
ROW=$(python3 -c "import json;print(json.load(open('benchmarks/benchmark_history.json'))['results'][-1]['version'])")
sed -i "s/\"version\": \"$ROW\"/\"version\": \"$NEW\"/" benchmarks/benchmark_history.json
git diff --stat benchmarks/benchmark_history.json   # 1 insertion(+), 1 deletion(-)

# 3. Prove nothing is left behind — scoped to the seven carriers
git grep -nF "$OLD" -- pyproject.toml src/torchada/__init__.py \
    src/torchada/csrc/ops.h tests/test_platform.py \
    examples/extension_setup.py README.md README_CN.md
# No output expected. The scope is required: this file and AGENTS.md quote versions
# as examples, so an unscoped grep always hits them and proves nothing.
python -m pytest tests/test_platform.py -q

# 4. Commit the bump on its own
git add pyproject.toml src/torchada/__init__.py src/torchada/csrc/ops.h \
        tests/test_platform.py examples/extension_setup.py README.md README_CN.md \
        benchmarks/benchmark_history.json
git commit -m "chore: bump torchada to $NEW"
```

### One data row rides along

`benchmarks/benchmark_history.json` holds one row per measured version, and the newest
row stands for the current release. Include it in the bump: relabel that row's `version`
to the new number and leave its numbers as they are. They were not re-measured, the
benchmark is not load-bearing, and the file only has to stay aligned with the release it
points at. Older rows keep the version they were measured at, so the edit is exactly one
changed line — `git diff --stat` shows `1 insertion(+), 1 deletion(-)` and nothing else,
which is how you prove no numbers moved.

The numbers are produced by `benchmarks/benchmark_overhead.py`, which keys rows on
`(version, platform)`: `--save` appends a row for a version that has none and replaces
the row of the version it runs on. If a hot path actually changed, run `--save` instead
of editing, and update the performance tables in both READMEs in the same PR.

### Keep the split when merging

Merge with rebase or a merge commit so `main` keeps the work commit and the bump
commit separate. If the pull request has to be squashed, keep both log entries in the
squash message:

```
* fix(_patch): ...

* chore: bump torchada to 0.1.104
```

## Publishing to PyPI

Pull requests that change `pyproject.toml` or the publishing workflow build and
check the wheel and sdist. On a push to `main`, the workflow compares
`[project].version` before and after the push. A version change builds and
publishes both distributions from the pushed commit.

The publish job uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
The PyPI project's publisher uses owner `MooreThreads`, repository `torchada`,
workflow filename `publish-pypi.yml`, and GitHub environment `pypi`. The
environment allows deployments from `main`.

If publishing fails, check the PyPI release files before retrying the job.
PyPI filenames are immutable. For a partial upload, verify the hashes of the
uploaded files against the workflow artifact before uploading any missing files
from the same artifact. `./scripts/publish.sh --build` builds locally for
inspection.

## Commit Messages

Use a conventional prefix, optionally scoped to the touched module:

```
fix(_patch): synchronize CUDA and MUSA visible devices
feat(device): register the device factory as the FX device builtin
perf(moe): tune the Nemotron MTP decode row on S5000
docs: refresh the READMEs against recent merged PRs
test: skip the legacy Inductor heuristic copy tests on torch_musa >= 2.11.0.post2
chore: bump torchada to 0.1.103
```

- Imperative mood, lowercase after the colon, no trailing period, aim for <= 72 characters.
- Put the *why* and the evidence in the body: measured numbers, the `torch` /
  `torch_musa` versions involved, the failure that motivated the change.
- Reference the issue when there is one (`Fixes #101`).
- Keep the bump commit message to exactly the bump — nothing else in that commit.

## Adding New Patches

1. Add a patch function in `src/torchada/_patch.py`:

```python
@patch_function
@requires_import("torch_musa")
def _patch_feature_name():
    """Docstring explaining what this patch does and why it is safe."""
    original_func = torch.module.func

    def patched_func(*args, **kwargs):
        # Translation logic
        return original_func(*args, **kwargs)

    torch.module.func = patched_func
```

2. Gate version-dependent behavior on the `torch_musa` version through the shared proxy
   rather than ad-hoc comparisons. An unknown version ranks lowest, so the
   conservative workaround stays armed:

```python
from ._version import version_of

if version_of(getattr(torch.musa, "__version__", None)) < "2.11.0.post2":
    ...  # workaround for everything older than the fix
```

3. Keep hot paths cheap — cache attributes in `__dict__`, keep the string translation
   cache, avoid per-call imports. Overhead is measured in hundreds of nanoseconds.

4. Add tests next to the matching feature area, including the disabled/older-version path.

5. Update documentation in `README.md` **and** `README_CN.md`. If the patch adds a new
   `TORCHADA_*` environment variable or a new invariant, update `AGENTS.md` too.

## Critical Constraints

1. **Never patch** `torch.cuda.is_available()` or `torch.version.cuda` by default — downstream projects use them for platform detection. The only allowed exception is the explicit opt-in switch `TORCHADA_FORCE_CUDA_AVAILABLE`, which redirects `torch.cuda.is_available()` to `torch.musa.is_available()` for unmodifiable CUDA-only projects; an unset or non-truthy value must keep the original behavior
2. **Import order matters**: `import torchada` must come before other torch imports in user code
3. **MUSA tensors use `PrivateUse1` dispatch key**, not `CUDA` — always translate dispatch keys
4. **Keep file ownership 1000:1000** when running formatters in Docker
5. **Version bumps are their own commit** — see [Version Bumps](#version-bumps)

## Review Comments

- **Answer the thread, then resolve it.** Once the fix for a per-line comment is
  pushed, reply with what changed (and the commit) and click *Resolve conversation*.
  A thread left open after the fix reads as unfinished work, and the PR's unresolved
  count stops being a signal.
- **Resolved means handled, not agreed.** Declining a suggestion is fine — say why and
  resolve it; the reviewer can reopen it. Do not resolve a thread you have not
  answered, and do not bulk-resolve just to clear the count.
- If you cannot resolve it yourself (no write access), say in the thread that the fix
  is in and ask the author to resolve it.

## Submitting Changes

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes (pre-commit hooks will auto-format on commit)
4. Add tests for new functionality
5. Ensure all tests pass
6. Unless this is a documentation-only PR, add the version bump commit
   (`chore: bump torchada to X`) as the final commit
7. Submit a pull request — GitHub pre-fills `.github/PULL_REQUEST_TEMPLATE.md`, which
   is the checklist below in the place you will actually see it

### Pull request checklist

- [ ] At least two commits: the work, then `chore: bump torchada to <version>` (documentation-only PR: no bump commit)
- [ ] `git grep -nF '<old version>' -- <the seven carriers>` returns nothing
- [ ] Newest `benchmarks/benchmark_history.json` row relabeled to `<version>` (`git diff --stat`: one insertion, one deletion)
- [ ] `pre-commit run --all-files` passes
- [ ] Tests pass (`pytest tests/`), or the PR states which subset ran and why
- [ ] `README.md` and `README_CN.md` updated for anything user-visible
- [ ] Benchmarks re-run (`--save`) if a hot path changed, with the README tables updated
- [ ] The PR description names the exact `torch`, `torch_musa`, driver, and hardware versions used for validation
- [ ] Every review thread you addressed is answered and resolved (see [Review Comments](#review-comments))
