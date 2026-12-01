# Input and output contract

## Shared NPZ format

Arrays must be numeric or Unicode; loading never enables pickle.

|Key|Shape|Meaning|
|---|---|---|
|`ids`|`(materials,)`|Unique, nonempty observed material IDs|
|`populations`|`(materials,)`, optional|Supplied repeated identity/population IDs; defaults to distinct sample IDs|
|`sampling_blocks`|`(materials,)`, optional|Whole blocks for ROEF holdout; defaults to populations|
|source name, e.g. `cp`, `ITS`|`(materials, positions)`|An aligned genetic source; sources can have different lengths|
|`dna`|`(regions, materials, positions)`, optional|Independent-region input for a combined backbone|
|`region_blocks`|`(regions,)`, optional|Equal labels identify linked pieces, concatenated before integration|

DNA is encoded as A=0, C=1, G=2, T=3, unknown=4. Invariant columns remain in the alignment. Unknown positions are integrated by the sequence kernels. Omitted markers are not converted into independent loci.

Every occurrence of the same population/identity ID must be in the same sampling block. Distinct voucher identities must remain distinct even when their collecting-locality block is shared. When biological populations are unknown, use separate observation or confirmed voucher IDs and retain their meaning in study notes.

`prepare` accepts one or more `--fasta SOURCE=FILE` arguments. Each file is already aligned internally. It joins the union of sample IDs and fills missing source rows with unknowns. FASTA identifiers are the first whitespace-delimited word in the header. It performs no sequence alignment or automated specimen identification. Source names from this command use letters, digits and underscores, starting with a letter.

## Metadata

Metadata JSON is keyed by material ID:

```json
{
  "sample_01": {
    "reviewed_name": "Genus species var. name",
    "voucher": "Voucher001",
    "study": "Published source or study label",
    "population_id": "deme_01",
    "sampling_block": "collecting_block_01",
    "wild_locality": "Locality description",
    "accessions": "GenBank accession(s)"
  }
}
```

During `prepare`, `population_id` and `sampling_block` set the NPZ arrays. At inference time, those arrays control grouping; `reviewed_name`, `voucher`, locality and other display fields do not enter fitting. For an existing NPZ, editing metadata does not change the NPZ identities.

## Modes and representatives

- `analyze --tree-mode per-source`: each named source has its own backbone, using sufficiently observed samples. Source-only samples stay in the atlas. A source with fewer than four usable units is recorded as omitted from tree fitting.
- `analyze --tree-mode combined` and `backbone`: one tree from all inherited regions. `dna`, when present, supplies the regions; otherwise each named matrix is one region. This is a common-topology model and should be chosen in keeping with the biological question.
- `analyze --tree-mode none`: only the evidence atlas.
- Regional backbones require distinct represented units. `--representatives best-covered` explicitly selects the observed sample with the greatest total coverage per supplied identity; ties use input order. The designated outgroup is retained for its own unit. Output lists selected and omitted input indices.
- `--outgroup` names an observed sample. Internally it is moved to the last position, and the output records the resulting ID order. Without it all quartet roots are marginalized; the drawing origin is arbitrary.

## Outputs

`analyze` creates:

```text
report.html               Single-file interactive report
result.json               Run summary, included/omitted sources
protocol.json             Input and configuration fingerprints
roef/atlas.json           Per-source samples, edges, units, features and refits
roef/models/              Saved source-reference models and sample ID indexes
backbones/source_*/       Source-specific inference (or backbone/ for combined)
  backbone.nwk            Selected unrooted topology, quoted sample labels
  competing_trees.nwk     Tied topologies found during search
  evidence.npz            Quartet identities and three log-evidences each
  result.json             Inference result, representative mapping, search trace
  protocol.json           DNA, identity, configuration and kernel fingerprints
  evidence_cache/         Atomic per-quartet checkpoints
```

ROEF edges record exact material indices, source, comparison coverage, diagnostic contributions and refit counts. The `repeatable` rule uses at least eight eligible refits and a repetition rate at least 0.8. A single input alignment provides refit reproducibility; cross-alignment agreement requires running alternate alignments and comparing them separately. Generic reports label the available single-alignment evidence accordingly.

Backbone scores are sums of overlapping quartet evidence, with topology-independent constants removed. They are used to compare trees under a fixed evidence set. Raw sums from different panel sets are not directly comparable; tied-search counts are not posterior probabilities or bootstrap support.

## New-sample queries

Use a saved `.npz` under `roef/models/`, retaining its neighboring `.json` ID index:

```sh
radiation-phylo query --model outputs/demo/roef/models/cp_HASH.npz --data new_samples.npz --source cp --out outputs/query --exclude-matching-population
```

Replace `cp_HASH.npz` by the actual saved filename. Queries must retain training alignment coordinates. `queries.json` reports reference scores and weights using all variable source positions. A reference weight describes this fitted sequence-reference distribution; it is not a hybrid ancestry proportion.

## Advanced formats

`history` retains the legacy `dna[region,material,position]` or `cp`/`ITS` format and an integer outgroup index. It accepts 4–6 observation tips and 0/1 event; five tips are the independently confirmed scale. Supply genuinely independent regions, or treat cp and ITS as their two inherited sources. The advanced reader does not implement the new `region_blocks` grouping: pre-concatenate linked pieces. It also does not aggregate repeated population observations.

`predict fit/predict` uses the separate ROEF-DR contract (`x`, `y`, optional `ids`, or aligned FASTA). Training requires at least 18 independent paired representatives. See `research/roef_dr.md` for its own model and score scope.
