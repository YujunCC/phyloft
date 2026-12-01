# Methods and supported claims

## A common workflow

Discover source-specific genetic connections and diagnostic units; fit global relationship backbones; compare units and names after fitting; optionally evaluate a focused demographic history. The shared workflow preserves sample, repeated-identity, holdout-block and taxonomic layers. The modules keep their own statistical targets.

## ROEF atlas

The atlas uses the source-local reference model, sparse foreground/background feature units, exact score bounds across possible completions of missing diagnostic bases, and block-held-out refits. Unknown samples remain unresolved when their available sequence has no distinguishing evidence. Each source refit is checkpointed independently, with seed `run_seed + source_index`. Available individual observations are retained.

The 2026-11-06 reference experiment found 86.1% new-population ancestral-unit retrieval with full reference evidence; the older reference-emission control was 86.8%. The new 32-position adaptive query reached 76.2%, without a confirmed gain over its prespecified controls. Thus the default atlas uses full source evidence. A separate 3% artificial-gap stress test supported local masking over global column deletion. The interface makes the tested task, refit denominators and missing-data bounds inspectable.

These algorithms support candidate discovery and classification checking. A diagnostic unit is a particular set of observed DNA features, and may overlap other units. Its interpretation as a biological lineage requires the corresponding evidence assessment.

## Adaptive regional lineage integration

Within each inherited region, site probabilities are multiplied conditional on a shared genealogy before integrating genealogy, coalescent time and local geometry. Four root placements plus a balanced root are marginalized for unrooted internal quartets. A supplied external outgroup uses the frozen anchored geometry and an initial-panel calibration retained for added panels. Across regions, log evidence accumulates.

Global NNI/SPR topology search scores induced quartet relationships. Additional quartets distinguish competing high-scoring trees and provide witnesses across four subtrees incident to internal edges. Changed-split updates reproduce the full objective. Defaults retain 512 initial panels, two stages of at most 96 additional panels, 32 search rounds and cubature order 3.

The installed default starts from NJ/average-linkage trees. `--pair-start` adds the frozen pair-model initializer and its normalized distance starts used in the comparison. `--search-mode nni` selects the separate memory-controlled empirical adapter. These settings appear in every protocol/result; benchmark performance is attached to its actual search/initializer configuration.

The independent 36-dataset JC69 comparison (7/12/24 units, 48 regions of 250 bp) reported internal-branch F1 0.6769 versus 0.6469 for fixed panels, 0.6224 for strengthened ASTRAL, 0.5450 for CASTER-site and 0.6399 for concatenated IQ-TREE. The two prespecified primary comparisons passed Holm correction. At 24 units, adaptation exceeded matched-count random completion by 0.0588 F1. Median end-to-end time was 66.8 s versus 10.9 s for strengthened ASTRAL. These experiments tested tree recovery without gene-flow events, with one observation per sampled population.

The backbone provides topology rather than a joint demographic history or fitted branch lengths. A source-specific Haworthia tree summarizes that source's relationships; it has fewer independent genealogies than the multi-region comparison.

## Complete-likelihood history

The advanced model enumerates pulse time families, sums discrete coalescent paths and routes, and numerically integrates waiting times and region rates. It fits a shared small-target history and reports source genealogy posteriors.

On 48 independent five-tip datasets, the repaired model recovered 19/32 correct displayed-tree sets and 11/32 rooted network topologies when the event count was supplied, with 16/16 tree recoveries. Median compute time was 9446 s. External comparisons used different computational budgets. Unknown-event-count inference detected 9/32 contacts. Independent denser integration changed rankings in two of six audited cases. The module is therefore exposed as an optional detailed-history analysis, with numerical settings and candidates retained.

## ROEF-DR

The frozen dual residual model predicts a linked target sequence distribution from a source alignment, evaluated on held-out paired observations. It retains the baseline target mixture and corrects marginal base-state and whole-component biases with source kernels. Its principal metric is cross-source predictive DNA score. Reference mixture weights and historical inheritance parameters are stored as different quantities.

## Classification reports

The generic report displays calculated evidence and name-checking prompts. Curated Haworthia recommendations additionally use field, cultivation, morphology, flowering and geographical observations. Those recommendations remain a separately attributed case study, and are not encoded as a general classifier.

Historical full notes and result summaries are archived in `docs/research/`. Their original working-directory commands and relative links refer to the research workspace; use the current installed interface for new input.
