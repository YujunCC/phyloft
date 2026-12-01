# Reproducibility and release validation

## Install and test the distributable

```sh
python -m pip install ".[dev]"
python -m pytest -q
python benchmarks/reproduce_frozen_case.py --out outputs/regression
```

The release tests are self-contained. They check exact incremental versus full scoring, full tip coverage, provenance grouping, missing-call bounds, synthetic CLI/report runs, input/configuration invalidation, search-stage recovery, and numerical regression of extracted kernels against frozen outputs. No historical result directory or external executable is needed.

The packaged seven-tip DNA is simulated input from the existing frozen confirmation, with the input and evidence hashes supplied in the benchmark fixture record. `reproduce_frozen_case.py` compares recomputed local evidence and performs global search starting from the recorded initializer set. It is a regression replay of an existing case, not new independent validation.

Benchmark aggregate JSON files contain the frozen experiment's case-level summaries and comparisons. Re-running all external comparisons additionally requires the original simulation protocol, IQ-TREE, ASTRAL/ASTER and CASTER-site versions, commands, seeds and compute budgets. Those executables are not bundled. The release carries the relevant protocol and analysis scripts under `benchmarks/frozen_research/` for archival review; the original research runner layout must be reconstructed to execute that full historical workflow. The standalone seven-tip replay is the installable numerical-regression path.

## Numerical identity and software changes

`SCIENTIFIC_SOURCE_MANIFEST.json` lists hashes of scientific modules copied from the research workspace. The regional numerical library was extracted by AST from four research files. Imports, unused runner dependencies and cache-source hashing were adapted; the probability and integration functions retain their original operations. A frozen array fixture and source-location record test numerical agreement.

New release adapters add input validation, explicit representatives, metadata, quoted Newick, source checkpoints, saved-model queries, a generic report, and unified commands. Core research scripts and frozen result snapshots are not overwritten.

## Resource and recovery behavior

One numerical thread is the default. No background worker is launched automatically. The command runs in its invoking process. Use an operating-system job manager if independent background execution is required.

Core workflows commit one source result, one quartet integral and completed search stages atomically. Resuming validates DNA, identities, settings, and packaged kernel hashes. Incomplete source refits/search stages restart, while committed quartet and earlier-stage results are reused. Input changes require a new output directory. Advanced complete-likelihood history keeps its original final-write behavior and currently lacks per-stage recovery.

## Release checklist

- Record exact installed package version and import path.
- Test the wheel from a directory outside the checkout with user site and PYTHONPATH disabled.
- Run both the artificial end-to-end workbench and the frozen numerical replay.
- Check the generated report's JavaScript and sample endpoints.
- Build wheel and source distribution; archive hashes and verification results.
- Check version, license, authorship and citation metadata before each release.

The verified environment can be recreated with `python -m pip install -c requirements-verified.txt ".[dev]"`; the constraint file records the actual Windows/Python 3.12 dependency set. The ordinary dependency ranges also support other compatible environments.

For the optional offline UI check, install Node.js and run `node tests/verify_report.cjs examples/demo_report.html`. This executes the embedded script with DOM stubs, checks source filters, sample details, SVG endpoints and tree leaf coverage. It does not test browser rendering.

Platform support is advertised according to actual validation, recorded in `RELEASE_VERIFICATION.json`. A Windows/Linux CI definition is supplied for subsequent repository execution; a supplied CI file does not establish that those remote jobs have run.
