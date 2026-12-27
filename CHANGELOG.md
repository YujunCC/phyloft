# Changelog

## 0.18.2 — 2026-12-27

- Fixed post-fit voucher auditing (`audit_patchwork_database` in `radiation_phylo.roef_audit`) so coarse multi-species clade units no longer mask dual-source misidentifications: unit-level audit evidence is now restricted to taxonomically pure repeatable units ($\ge 75\%$ single heterospecific taxon and zero conspecifics).
- Added unit test `test_audit_dual_source_misidentification_not_swamped_by_coarse_clade_units` in `tests/test_roef_v2_extensions.py` (`46/46` tests passing).
- Updated `README.md`, `README.zh-CN.md`, and `docs/METHODS.md` with verified v2.0 ROEF multi-signal, open-set three-state, voucher-auditing perturbation, *Haworthia* s.l. ($n = 419$), and *Paphiopedilum* section *Barbata* ($n = 160$) benchmarks.
- Preserved all 103 frozen scientific kernel files and existing numerical regressions without modification.

## 0.18.1 — 2026-12-25

- Added two open-set safeguards to `classify_openset_barcode` in `radiation_phylo.roef_audit`: (1) a canonical anti-symplesiomorphy contradiction guard (`max_contradiction = ln(9)`, matching ROEF's core 9:1 log-odds scale) preventing divergent outgroups from matching unrooted bipartitions via shared ancestral states while contradicting derived diagnostic features; and (2) optional `reference_encoded` polymorphic IUPAC heterozygote verification so compact indel-heavy panels do not mask heterozygous SNP peaks.
- Tightened `radiation_phylo.roef_multisignal` core unit discovery (`ln(9)` on unambiguous homozygous SNPs and clean SIC indels prior to heterozygous bridging projection), added mononucleotide homopolymer-run slippage filtering (`max_homopolymer_run = 6`) and terminal/all-gap padding neutralization, and exported raw empirical feature counts alongside smoothed scoring parameters.
- Preserved all 103 frozen scientific kernel files and existing numerical regressions without modification.

## 0.18.0 — 2026-12-20

- Added `radiation_phylo.roef_multisignal` and `phyloft roef --multisignal-fasta` for exact 4-bit IUPAC ambiguity/heterozygote marginal likelihoods, tightened missing-data bounds, and marker-aware Simple Indel Coding (`--min-indel-length 2`, `--gap-radius 1` defaults to filter 1-bp homopolymer slippage while retaining structural internal indels).
- Fixed Bayes relative-enrichment (`lift`) reference normalization when outgroup references all carry negative log-evidence, rescuing cleanly isolated groups previously dropped into `unresolved` while reducing to frozen ROEF v1 (`< 1e-12`) on standard `ACGT?` inputs.
- Added `radiation_phylo.roef_multilocus` and `phyloft multilocus` for scalable multi-locus ($K \gg 2$) overlapping factor discovery and parameter-free Buneman four-point binomial symmetry tests separating rapid-radiation incomplete lineage sorting from reticulate introgression.
- Added `radiation_phylo.roef_audit` and `phyloft audit` for post-fit curatorial database auditing (`taxonomy_input=False`), separating multi-source putative voucher misidentifications from single-source organelle capture / single-marker embeddings, plus open-set 3-state diagnostic barcoding.
- Preserved all 103 frozen scientific kernel files and existing numerical regressions without modification.

## 0.17.1 — 2026-12-02

- Added author ORCID (`0009-0005-1741-7931`) to `CITATION.cff` and added `.zenodo.json` for Zenodo software archival and DOI minting.
- No changes to scientific algorithms, command interfaces, or frozen numerical kernels.

## 0.17.0 — 2026-12-01

- Named the public project PHYLOFT; retained the ROEF method name.
- Added the phyloft, phyloft-roef and phyloft-backbone command aliases; retained existing radiation-* commands and the radiation_phylo import path.
- Added BSD-3-Clause licensing and software citation metadata for 雨筠YujunCC.
- Added bilingual usage documentation, release verification and GitHub CI.
- Retained the candidate's scientific algorithms and frozen numerical regression.
- Reviewed the English and Chinese READMEs using the 说人话 editing skill.

## 0.17.0rc1 — 2026-11-20

- Curated installable dependency closure of the existing scientific implementations.
- Extracted frozen regional sequence-integration functions into an internal package module.
- Added a unified prepare/roef/backbone/analyze/query command interface.
- Added generic offline workbench with sample-level line endpoints and source trees.
- Added explicit specimen/population/sampling-block contracts and representative policies.
- Added atomic source/quartet/search-stage checkpoints and input/configuration validation.
- Preserved separate advanced complete-likelihood history and ROEF-DR interfaces.
- Added artificial examples, a frozen numerical regression case, documentation and CI configuration.
- Prepared as a local candidate with authorship, license and citation pending at that time.
