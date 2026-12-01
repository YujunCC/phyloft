# PHYLOFT 0.17.0

First public release of PHYLOFT, by 雨筠YujunCC, under BSD-3-Clause.

The package brings together ROEF sample connections, diagnostic groups, adaptive regional backbone inference and an offline classification report. It includes aligned synthetic examples, Newick output, saved-reference queries and resumable core analyses. Advanced demographic history and ROEF-DR interfaces remain available.

Install the wheel with `python -m pip install phyloft-0.17.0-py3-none-any.whl`, or unpack the source archive and run `python -m pip install .`. Python 3.11 or 3.12 is required. Open `examples/demo_report.html` for a precomputed example. The main command is `phyloft`; earlier `radiation-*` commands and `radiation_phylo` imports are retained.

Users of the local radiation-phylo candidate should uninstall that distribution before installing PHYLOFT in the same environment: both distributions provide the same import package. Alternatively, create a new virtual environment.

This release preserves the frozen scientific kernels and adds public packaging, documentation and citation metadata. Existing benchmark results and their settings are described in `docs/METHODS.md`. `RELEASE_VERIFICATION.json` records software checks. Comparative experiments are not rerun as part of this packaging release.

GitHub is the distribution channel for this version. No PyPI publication is included in this release.
