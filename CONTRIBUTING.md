# Contributing to PHYLOFT

Install with `python -m pip install -e ".[dev]"`; run `python -m pytest -q` and the frozen replay described in `docs/REPRODUCIBILITY.md`.

The scientific kernels are frozen. Changes to model probabilities, integration, reference fitting or search settings require a separately versioned numerical comparison. Interface fixes should preserve the frozen regression. Keep input identities, provenance and source coordinates in outputs; taxonomic display names must not become training labels.

Generic examples must use synthetic or explicitly redistributable data. Record seeds and comparison budgets for new benchmark claims. Large cached experiments, external executables, private field notes and paper PDFs do not belong in the source package.

Report bugs through GitHub Issues with the package version, command, error message and a small shareable input that reproduces the problem. Do not include credentials or private collecting-locality records.

The project is licensed under BSD-3-Clause. Contributions are accepted under that license. Supply attribution and redistribution terms for any added empirical data. CI checks Windows/Linux and Python 3.11/3.12.
