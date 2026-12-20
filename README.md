# PHYLOFT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24742273.svg)](https://doi.org/10.5281/zenodo.24742273)

**PHYlogenetic Links, Overlapping Features and Trees.**

PHYLOFT grew out of research on classification and evolution in **Haworthia**. Shallow genetic divergence, hybridization and different genetic connections among populations motivated a framework that preserves sample-level evidence and examines existing names after fitting. The methods can also be used to study other difficult taxonomic groups.

The package retains three complementary methods:

- **ROEF** finds connections within each DNA source and overlapping groups of samples with diagnostic features. It shows the supporting bases and how missing data affect membership.
- **Adaptive regional lineage integration** builds a global relationship tree from aligned inherited regions. It integrates local genealogies and adds four-sample comparisons where they help distinguish competing trees.
- **Detailed history inference (complete likelihood)** compares demographic histories with zero or one gene-flow pulse for a small set of terminal units. It integrates coalescent paths and source genealogies to fit candidate histories and their parameters. The implementation accepts 4–6 units; comparative confirmation covered five, with substantially greater computational cost than backbone inference.

The shared report displays ROEF connections, source trees, diagnostic positions and existing names together. Detailed history inference runs separately and produces its own candidate-history results and report. Samples remain the observations; supplied population identities control repeated sampling; species and variety names are added after fitting.

[中文说明](README.zh-CN.md) · [Input formats](docs/INPUTS.md) · [Methods and results](docs/METHODS.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Method contributions

- **Evidence completion guided by competing trees.** Adaptive regional lineage integration preserves a shared genealogy within each inherited region and selects additional four-sample comparisons that distinguish candidate topologies. Exact incremental scoring reuses unchanged parts of the objective during tree search. The frozen simulation comparison supports an improvement in tree accuracy under its tested conditions; runtime is higher than strengthened ASTRAL.
- **Overlapping, inspectable evidence for classification.** ROEF retains source-specific sample connections and overlapping diagnostic groups. Exact score bounds show whether missing diagnostic bases can change membership, while whole-block holdouts check reproducibility beyond the fitted samples. Its current contribution is the evidence workflow and classification outputs; the new-population retrieval experiment did not establish an accuracy gain over the older reference-model control.
- **Explicit comparison of focused history hypotheses.** The complete-likelihood framework compares branching and gene-flow histories by integrating coalescent paths and source genealogies. It retains candidate histories and fitted parameters for inspection. Validation covers small targets; network recovery and computational cost remain the main constraints.

These contributions combine the model structure, evidence selection, computation and classification workflow. [Methods and results](docs/METHODS.md) describes the underlying methods, benchmark settings and validation for each module.

## Try it

Download the source archive or clone this repository, then open `examples/demo_report.html` in a browser. This artificial example works offline and includes two DNA sources. Click a sample or a connection to inspect the evidence. Enable candidate connections to see those that have not met the refit-repeatability threshold.

Use Python 3.11 or 3.12. From the repository directory:

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS, then install and run:

```sh
python -m pip install .
phyloft --version
phyloft analyze --data examples/paired_sources.npz --metadata examples/metadata.json --out outputs/demo --tree-mode per-source --replicates 12 --search-mode nni
```

Open `outputs/demo/report.html`. Twelve refits keep this walkthrough short; the default is 64. The precomputed report uses 64 refits and a smaller tree-search budget, recorded in `examples/demo_protocol.json`.

PHYLOFT runs on the CPU and defaults to one numerical thread. It needs neither external tree programs nor the original research directory. The exact environment used for release verification is listed in `requirements-verified.txt`.

## Choose an analysis

| Your question | Command | Main output |
| --- | --- | --- |
| Which samples share distinctive DNA features? | `phyloft roef` | Connections, overlapping feature groups and missing-data bounds |
| Which samples share SNPs, heterozygous double peaks and structural indels in aligned FASTAs? | `phyloft roef --multisignal-fasta` | Multi-signal ROEF atlas (`atlas.json`) with IUPAC and indel evidence |
| Which overlapping clades and reticulation hotspots recur across hundreds or thousands of loci? | `phyloft multilocus` | Primary backbone, secondary overlapping factors and quartet-asymmetry hotspots |
| Which database vouchers show cytonuclear conflict or alien embedding after unsupervised fitting? | `phyloft audit` | Post-fit curatorial audit (`audit.json`) separating dual-source vs single-source anomalies |
| What global tree fits independent inherited regions? | `phyloft backbone` | A Newick tree, competing trees and local evidence |
| Which branching and gene-flow histories fit a focused set of units? | `phyloft history` | Candidate histories, fitted parameters, a scaffold tree and a separate report |
| How do connections and source trees compare with existing names? | `phyloft analyze` | A single-file interactive report |
| How does a new sample relate to the reference collection? | `phyloft query` | Reference scores and weights |

Each command has `--help`. Existing `radiation-phylo`, `radiation-roef` and `radiation-backbone` commands remain available. The Python import name remains `radiation_phylo` for compatibility with existing scripts.

## Use your own sequences

Prepare one aligned FASTA file per DNA source. Use the same sample ID across files; a sample can be absent from one source. Combine linked plastid fragments into one source.

```sh
phyloft prepare --fasta cp=examples/cp.fasta --fasta ITS=examples/ITS.fasta --metadata examples/metadata.json --out outputs/input.npz
phyloft analyze --data outputs/input.npz --metadata outputs/input.metadata.json --out outputs/my_study --tree-mode per-source
```

Replace the example paths with your files. Metadata records names, vouchers and known population identities. Names are displayed and checked after fitting. For backbone inference, repeated population IDs require an explicit `--representatives best-covered` choice; the output records the selected samples.

For multiple independent regions, provide a numeric array with dimensions `region × sample × position`:

```sh
phyloft backbone --data examples/independent_regions.npz --out outputs/backbone
```

The [input guide](docs/INPUTS.md) describes array encoding, linked-region grouping, metadata and new-sample queries.

## Read the results

The report connects individual samples and lets you filter by DNA source. Connection lengths are for layout. A repeatable connection recurs in the specified block-held-out refits; an unresolved set records samples that the available observations cannot distinguish.

Diagnostic groups can overlap. Each group lists supporting bases and the range of scores allowed by missing bases. Tree branches show topology; this version does not estimate branch lengths or dates. Existing names are shown alongside the fitted results so researchers can investigate differences within or between named groups.

Main outputs are `report.html`, `result.json`, `protocol.json`, `roef/atlas.json` and source-specific `backbone.nwk` files. The protocol records input hashes and settings. Repeating a command in the same output directory resumes completed source fits, quartet integrals and search stages. An interrupted source fit or search stage restarts; changed inputs or settings require a new output directory.

## Methods and evidence

ROEF combines population-balanced reference scores, sparse diagnostic groups, exact score bounds for missing diagnostic bases, and refits that hold out whole sampling blocks. It fits each DNA source separately. By default, it uses all available variable source positions for reference scoring and a small set of positions for explanation.

The regional method integrates a shared genealogy within each inherited region, scores global trees using four-sample evidence, and adds comparisons that distinguish competing topologies. Incremental scoring reuses unchanged parts of the tree objective. The benchmark uses an observed outgroup, the pair-model initializer and NNI/SPR search:

```sh
phyloft backbone --data examples/frozen_seven_tip.npz --outgroup U6 --pair-start --out outputs/frozen
```

In the frozen 36-dataset simulated tree comparison, mean internal-branch F1 was **0.6769**, compared with 0.6469 for fixed panels, 0.6224 for strengthened ASTRAL, 0.5450 for CASTER-site and 0.6399 for concatenated IQ-TREE. The experiment covered 7, 12 and 24 populations, each with 48 regions of 250 bases, under the JC69 substitution model and without gene flow. Median end-to-end time was 66.8 seconds, compared with 10.9 seconds for strengthened ASTRAL.

In ROEF's separate new-population retrieval experiment, full-reference evidence reached 86.1%; the older reference-model control reached 86.8%. The current atlas adds inspectable sample connections, diagnostic groups and missing-data handling. The experimental 32-position query did not establish an accuracy improvement, so it is not the default.

[Methods and results](docs/METHODS.md) gives the assumptions, comparison settings and advanced models. Frozen summaries and scripts are in `benchmarks/`; the [reproduction guide](docs/REPRODUCIBILITY.md) explains what can be rerun directly.

## Detailed history inference and cross-source prediction

The complete-likelihood framework is the third method listed above. Use it to examine a focused set of units after identifying a biological question; its input format and computational settings differ from the backbone workflow. It writes `result.json`, `scaffold.nwk` and `report.html`. The shared `analyze` command runs ROEF and backbone inference; request the detailed history analysis explicitly:

```sh
phyloft history --help
```

This interface retains the original final-write behavior and has no per-stage recovery. See [Methods](docs/METHODS.md#complete-likelihood-history) for its model and validation, and [Inputs](docs/INPUTS.md#advanced-formats) for data requirements.

The package also retains `phyloft predict` for ROEF-DR cross-source sequence prediction. That prediction model has its own paired-training requirements, described in the method and input guides.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python benchmarks/reproduce_frozen_case.py --out outputs/regression
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and bug reports. Release checks cover installation, numerical regression, checkpoint recovery and report interactions. The numerical kernels are frozen; new model claims require new comparisons.

## Author, license and citation

Developed by **雨筠YujunCC** ([ORCID: 0009-0005-1741-7931](https://orcid.org/0009-0005-1741-7931)). PHYLOFT is released under the [BSD-3-Clause license](LICENSE).

To cite the software, use [CITATION.cff](CITATION.cff), GitHub's “Cite this repository” button, or the Zenodo archive DOI ([`10.5281/zenodo.24742273`](https://doi.org/10.5281/zenodo.24742273) for all versions; [`10.5281/zenodo.24742274`](https://doi.org/10.5281/zenodo.24742274) for `v0.17.1`), and record the version used. There is no associated paper yet; the software citation identifies the implementation used in an analysis.
