"""Multi-signal ROEF observations, connections and overlapping diagnostic units.

Extends the 4-state ACGT working model with two signals routinely discarded as
unknowns in Sanger and patchwork alignments:
1. Exact IUPAC ambiguity sets (e.g. heterozygous nuclear ITS double peaks Y/R/S/W/K/M),
   scored by proper marginal emission ratios and tightened signature bounds.
2. Marker-aware Simple Indel Coding (Simmons & Ochoterena 2000), strictly
   separating internal insertions/deletions flanked by sequenced bases from
   terminal unsequenced regions or nested longer deletions.

When an alignment contains only A/C/G/T/? without internal gaps or IUPAC codes,
all likelihoods, reference weights and unit bounds reduce to ROEF v1 to machine
precision. Taxonomic names never enter fitting.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import numpy as np
from scipy.special import gammaln, softmax, xlogy
from .roef_atlas import top_set, informative_neighbors

IUPAC_BITS: dict[str, int] = {
    'A': 1, 'C': 2, 'G': 4, 'T': 8, 'U': 8,
    'M': 3, 'R': 5, 'W': 9, 'S': 6, 'Y': 10, 'K': 12,
    'V': 7, 'H': 11, 'D': 13, 'B': 14,
    'N': 15, '?': 15, '.': 15, '-': 15,
}
BIT_TO_IUPAC: dict[int, str] = {
    1: 'A', 2: 'C', 4: 'G', 8: 'T',
    3: 'M', 5: 'R', 9: 'W', 6: 'S', 10: 'Y', 12: 'K',
    7: 'V', 11: 'H', 13: 'D', 14: 'B', 15: 'N',
}

# Precomputed 16 x 4 tables for 4-bit nucleotide masks (bits 0..3 = A,C,G,T)
_ALLOWED4 = np.array([[(m >> b) & 1 == 1 for b in range(4)] for m in range(16)], dtype=bool)
_ALLOWED4[0] = True
_CARD4 = _ALLOWED4.sum(axis=1)
_INFORMATIVE4 = (_CARD4 >= 1) & (_CARD4 < 4)
_WEIGHTS4 = np.zeros((16, 4), dtype=np.float64)
for _m in range(1, 15):
    _WEIGHTS4[_m] = _ALLOWED4[_m].astype(np.float64) / float(_CARD4[_m])

# Precomputed 3 x 2 tables for 2-state SIC indels (0=absent, 1=present, 2=missing/inapplicable)
_ALLOWED2 = np.array([[True, False], [False, True], [True, True]], dtype=bool)
_WEIGHTS2 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)


@dataclass
class IndelEvent:
    marker: str
    start_0based: int
    end_0based: int
    global_start_0based: int
    global_end_0based: int

    @property
    def length(self) -> int:
        return self.end_0based - self.start_0based

    @property
    def label(self) -> str:
        s1 = self.start_0based + 1
        e1 = self.end_0based
        coord = f'{s1}' if s1 == e1 else f'{s1}-{e1}'
        return f'{self.marker}:indel_{coord}({self.length}bp)'


@dataclass
class EncodedSource:
    """Aligned multi-signal representation of one inherited genetic source."""
    snp_masks: np.ndarray          # uint8 (n, L_snp), values in 1..15
    indel_states: np.ndarray       # uint8 (n, L_indel), 0=absent, 1=present, 2=missing
    indel_events: list[IndelEvent]
    marker_spans: list[tuple[str, int, int]]
    iupac_polymorphic_calls: list[dict]

    @property
    def n_materials(self) -> int:
        return int(self.snp_masks.shape[0])

    @property
    def n_snp_columns(self) -> int:
        return int(self.snp_masks.shape[1])

    @property
    def n_indel_features(self) -> int:
        return int(self.indel_states.shape[1])

    def observed_base_counts(self) -> np.ndarray:
        return _INFORMATIVE4[self.snp_masks].sum(axis=1)


def letters_to_snp_masks(letters: np.ndarray) -> np.ndarray:
    """Encode an aligned uppercase character matrix (n, L) into 4-bit IUPAC masks."""
    a = np.asarray(letters)
    if a.ndim != 2 or a.size == 0:
        raise ValueError('Expected a nonempty 2D aligned character matrix')
    flat = a.ravel()
    out = np.fromiter((IUPAC_BITS.get(str(ch).upper(), 15) for ch in flat), dtype=np.uint8, count=flat.size)
    return out.reshape(a.shape)


def dna_codes_to_encoded_source(dna: np.ndarray, source_name: str = 'source') -> EncodedSource:
    """Wrap a standard 0..4 uint8 DNA matrix into an EncodedSource (0..3->1,2,4,8; 4->15)."""
    x = np.asarray(dna, dtype=np.uint8)
    if x.ndim != 2 or np.any(x > 4):
        raise ValueError('DNA must be a 2D matrix with ACGT=0..3, missing=4')
    lut = np.array([1, 2, 4, 8, 15], dtype=np.uint8)
    return EncodedSource(
        snp_masks=lut[x],
        indel_states=np.empty((len(x), 0), dtype=np.uint8),
        indel_events=[],
        marker_spans=[(source_name, 0, x.shape[1])],
        iupac_polymorphic_calls=[],
    )


def _row_internal_gaps(
    sub_letters: np.ndarray,
    sub_masks: np.ndarray,
    min_marker_bases: int = 10,
    flank_anchor: int = 3,
):
    """Identify sequenced spans and strictly flanked internal gap runs per row.

    Requiring `flank_anchor` (default 3) contiguous sequenced nucleotides on both
    sides of a gap run rejects ragged primer-end stutter and alignment edge jitter
    while retaining clean biological insertions/deletions.
    """
    n, length = sub_letters.shape
    is_base = _INFORMATIVE4[sub_masks]
    is_gap = sub_letters == '-'
    is_unknown_char = (~is_base) & (~is_gap)
    spans = np.full((n, 2), -1, dtype=np.int32)
    row_gaps: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    fa = max(1, int(flank_anchor))
    for i in range(n):
        pos = np.flatnonzero(is_base[i])
        if len(pos) < min_marker_bases:
            continue
        c_min, c_max = int(pos[0]), int(pos[-1])
        spans[i] = (c_min, c_max)
        if c_max - c_min < 2 * fa:
            continue
        g = is_gap[i]
        padded = np.r_[False, g, False]
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        for s, e in zip(starts, ends):
            s_i, e_i = int(s), int(e)
            if (s_i - fa >= c_min and e_i + fa - 1 <= c_max
                    and is_base[i, s_i - fa:s_i].all()
                    and is_base[i, e_i:e_i + fa].all()):
                row_gaps[i].append((s_i, e_i))
    return spans, row_gaps, is_unknown_char


def extract_sic_indels(
    letters: np.ndarray,
    snp_masks: np.ndarray,
    marker_spans: list[tuple[str, int, int]],
    *,
    fit_rows: np.ndarray | None = None,
    min_marker_bases: int = 10,
    min_indel_length: int = 2,
    max_indel_length: int = 60,
    flank_anchor: int = 3,
    max_homopolymer_run: int = 6,
    homopolymer_exempt_length: int = 10,
) -> tuple[np.ndarray, list[IndelEvent]]:
    """Encode internal indels via marker-aware Simple Indel Coding (Simmons & Ochoterena 2000).

    Candidate indel intervals are discovered exclusively on `fit_rows` to prevent
    test-set leakage during holdout validation. Terminal unsequenced padding gaps,
    1-bp homopolymer slippage below `min_indel_length` (default 2), mononucleotide
    repeat-tract slippage (`>= max_homopolymer_run` consecutive identical bases for
    indels `< homopolymer_exempt_length`), unsequenced internal sub-amplicons
    (> `max_indel_length`), ragged stutter lacking `flank_anchor` contiguous flanking
    nucleotides, and strictly enclosing longer deletions are coded as missing (2) or skipped.
    """
    n = len(letters)
    fit_idx = np.arange(n, dtype=int) if fit_rows is None else np.asarray(fit_rows, dtype=int)
    fit_set = set(map(int, fit_idx.tolist()))
    fa = max(1, int(flank_anchor))
    min_len = max(1, int(min_indel_length))

    all_cols: list[np.ndarray] = []
    events: list[IndelEvent] = []

    for m_name, g_start, g_end in marker_spans:
        sub_let = letters[:, g_start:g_end]
        sub_msk = snp_masks[:, g_start:g_end]
        spans, row_gaps, is_unk = _row_internal_gaps(
            sub_let, sub_msk, min_marker_bases=min_marker_bases, flank_anchor=fa,
        )
        unk_prefix = np.concatenate([np.zeros((n, 1), dtype=np.int32), np.cumsum(is_unk, axis=1, dtype=np.int32)], axis=1)
        # Also collect raw unanchored internal gap intervals per row to detect strictly enclosing deletions
        raw_is_gap = sub_let == '-'
        all_raw_gaps: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for i in range(n):
            if spans[i, 0] < 0:
                continue
            g = raw_is_gap[i]
            pad = np.r_[False, g, False]
            for rs, re_ in zip(np.flatnonzero(pad[1:] & ~pad[:-1]), np.flatnonzero(~pad[1:] & pad[:-1])):
                all_raw_gaps[i].append((int(rs), int(re_)))

        discovered: set[tuple[int, int]] = set()
        for i in fit_set:
            for s, e in row_gaps[i]:
                if min_len <= (e - s) <= max_indel_length:
                    discovered.add((s, e))
        if not discovered:
            continue

        gap_sets = [set(glist) for glist in row_gaps]
        for s, e in sorted(discovered):
            col = np.full(n, 2, dtype=np.uint8)
            left_bound = max(0, s - fa)
            right_bound = min(sub_let.shape[1], e + fa)
            for i in range(n):
                c_min, c_max = int(spans[i, 0]), int(spans[i, 1])
                if c_min < 0 or c_min > left_bound or c_max < right_bound - 1:
                    continue
                if unk_prefix[i, right_bound] - unk_prefix[i, left_bound] > 0:
                    continue
                if (s, e) in gap_sets[i]:
                    col[i] = 1
                elif any(s2 <= s and e2 >= e and (s2, e2) != (s, e) for s2, e2 in all_raw_gaps[i]):
                    col[i] = 2
                else:
                    col[i] = 0
            # Retain only intervals that show both presence (1) and absence (0) within fit_rows
            fit_vals = col[fit_idx]
            if not ((fit_vals == 1).any() and (fit_vals == 0).any()):
                continue
            if max_homopolymer_run and max_homopolymer_run > 0 and (e - s) < homopolymer_exempt_length:
                ret_fit = fit_idx[fit_vals == 0]
                pad_h = int(max_homopolymer_run)
                w_start = max(0, s - pad_h)
                w_end = min(sub_let.shape[1], e + pad_h)
                win = sub_let[ret_fit, w_start:w_end]
                cons_cols = []
                for cj in range(win.shape[1]):
                    acgt = [str(ch).upper() for ch in win[:, cj].tolist() if str(ch).upper() in ('A', 'C', 'G', 'T')]
                    cons_cols.append(Counter(acgt).most_common(1)[0][0] if acgt else '?')
                in_homopolymer = False
                cur = 0
                for ch_k, grp in groupby(cons_cols):
                    r_len = len(list(grp))
                    rs_abs = w_start + cur
                    re_abs = rs_abs + r_len
                    cur += r_len
                    if ch_k in ('A', 'C', 'G', 'T') and r_len >= pad_h and rs_abs <= e and re_abs >= s:
                        in_homopolymer = True
                        break
                if in_homopolymer:
                    continue
            all_cols.append(col)
            events.append(IndelEvent(m_name, s, e, g_start + s, g_start + e))

    if not all_cols:
        return np.empty((n, 0), dtype=np.uint8), []
    return np.column_stack(all_cols), events


def _neutralize_terminal_and_allgap_padding(marker_letters: np.ndarray) -> np.ndarray:
    """Replace outgroup-only all-gap columns and terminal unsequenced '-' padding with '?'."""
    sub = np.array(marker_letters, copy=True)
    if sub.ndim != 2 or sub.size == 0:
        return sub
    obs = (sub != '-') & (sub != '?') & (sub != 'N') & (sub != 'n') & (sub != '.') & (sub != '')
    all_gap_col = ~obs.any(axis=0)
    if all_gap_col.any():
        sub[:, all_gap_col] = '?'
    has = obs.any(axis=1)
    first = np.argmax(obs, axis=1)
    last = sub.shape[1] - 1 - np.argmax(obs[:, ::-1], axis=1)
    cols = np.arange(sub.shape[1])[None, :]
    term = (~has[:, None]) | (cols < first[:, None]) | (cols > last[:, None])
    sub[term & (sub == '-')] = '?'
    return sub


def encode_multisignal_alignment(
    raw_markers: list[tuple[str, np.ndarray, int]] | np.ndarray,
    *,
    source_name: str = 'source',
    fit_rows: np.ndarray | None = None,
    include_indels: bool = True,
    include_iupac: bool = True,
    gap_radius: int = 1,
    min_indel_length: int = 2,
    max_indel_length: int = 60,
    flank_anchor: int = 3,
    min_marker_bases: int = 10,
    max_homopolymer_run: int = 6,
) -> EncodedSource:
    """Encode raw marker character matrices into SNP+IUPAC masks and SIC indels.

    Defaults (`gap_radius=1`, `min_indel_length=2`, `flank_anchor=3`,
    `max_homopolymer_run=6`) protect gap-adjacent SNPs/IUPAC calls from internal
    alignment edge collisions (without penalizing terminal padding or outgroup-only
    gap columns) and discard homopolymer slippage indels while retaining clean
    structural >= 2-bp indels.
    """
    from .roef_observations import local_call_mask

    if isinstance(raw_markers, np.ndarray):
        letters = _neutralize_terminal_and_allgap_padding(np.asarray(raw_markers))
        marker_spans = [(source_name, 0, letters.shape[1])]
    else:
        parts = []
        marker_spans = []
        offset = 0
        for m_name, m_letters, _ in raw_markers:
            arr = _neutralize_terminal_and_allgap_padding(np.asarray(m_letters))
            parts.append(arr)
            marker_spans.append((str(m_name), offset, offset + arr.shape[1]))
            offset += arr.shape[1]
        letters = np.concatenate(parts, axis=1)

    snp_masks = letters_to_snp_masks(letters)
    if not include_iupac:
        snp_masks = np.where(_CARD4[snp_masks] == 1, snp_masks, np.uint8(15))

    if gap_radius > 0:
        for _, s, e in marker_spans:
            keep = local_call_mask(letters[:, s:e], gap_radius=gap_radius)
            # If include_iupac=True, also preserve IUPAC calls not within gap_radius of internal '-'
            if include_iupac:
                sub = letters[:, s:e]
                gap = sub == '-'
                near = gap.copy()
                for k in range(1, gap_radius + 1):
                    near[:, k:] |= gap[:, :-k]
                    near[:, :-k] |= gap[:, k:]
                keep = (_INFORMATIVE4[snp_masks[:, s:e]]) & (~near)
            sub_m = snp_masks[:, s:e]
            sub_m[~keep] = 15
            snp_masks[:, s:e] = sub_m

    if include_indels:
        indel_states, indel_events = extract_sic_indels(
            letters, letters_to_snp_masks(letters), marker_spans,
            fit_rows=fit_rows, min_marker_bases=min_marker_bases,
            min_indel_length=min_indel_length, max_indel_length=max_indel_length,
            flank_anchor=flank_anchor, max_homopolymer_run=max_homopolymer_run,
        )
    else:
        indel_states = np.empty((len(letters), 0), dtype=np.uint8)
        indel_events = []

    # Audit 2-fold IUPAC heterozygous/ambiguous calls sitting on polymorphic SNP columns
    exact_single = _CARD4[snp_masks] == 1
    poly_calls: list[dict] = []
    if include_iupac:
        two_fold = np.flatnonzero(_CARD4[snp_masks] == 2)
        if len(two_fold):
            col_has_base = np.stack([(snp_masks == (1 << b)).any(axis=0) for b in range(4)], axis=-1)
            poly_cols = col_has_base.sum(axis=-1) >= 2
            rows_2, cols_2 = np.nonzero((_CARD4[snp_masks] == 2) & poly_cols[None, :])
            for r_i, c_i in zip(rows_2.tolist(), cols_2.tolist()):
                m_val = int(snp_masks[r_i, c_i])
                m_label, local_col = source_name, c_i + 1
                for mn, gs, ge in marker_spans:
                    if gs <= c_i < ge:
                        m_label, local_col = mn, c_i - gs + 1
                        break
                alleles = ['ACGT'[b] for b in range(4) if (m_val >> b) & 1]
                col_alleles = ['ACGT'[b] for b in range(4) if col_has_base[c_i, b]]
                poly_calls.append(dict(
                    material=r_i,
                    column_0based=c_i,
                    marker=m_label,
                    marker_column_1based=local_col,
                    iupac=BIT_TO_IUPAC.get(m_val, '?'),
                    alleles=alleles,
                    column_observed_alleles=col_alleles,
                ))

    return EncodedSource(
        snp_masks=snp_masks,
        indel_states=indel_states,
        indel_events=indel_events,
        marker_spans=marker_spans,
        iupac_polymorphic_calls=poly_calls,
    )


def subset_encoded_source(
    encoded: EncodedSource,
    row_indices: np.ndarray,
    *,
    snp_col_mask: np.ndarray | None = None,
    indel_col_mask: np.ndarray | None = None,
) -> EncodedSource:
    """Slice rows (and optionally feature columns) of an EncodedSource."""
    idx = np.asarray(row_indices, dtype=int)
    sm = encoded.snp_masks[idx]
    if snp_col_mask is not None:
        sm = sm[:, snp_col_mask]
    im = encoded.indel_states[idx]
    iev = list(encoded.indel_events)
    if indel_col_mask is not None and im.shape[1] > 0:
        keep = np.asarray(indel_col_mask, dtype=bool)
        im = im[:, keep]
        iev = [ev for ev, flag in zip(iev, keep.tolist()) if flag]
    return EncodedSource(
        snp_masks=sm,
        indel_states=im,
        indel_events=iev,
        marker_spans=list(encoded.marker_spans),
        iupac_polymorphic_calls=[],
    )


@dataclass
class MultiSignalConnectionModel:
    """Population-balanced reference connection model over 4-state SNPs + 2-state SIC indels."""
    snp_reference: np.ndarray      # uint8 (n_ref, n_var_snp)
    indel_reference: np.ndarray    # uint8 (n_ref, n_var_indel)
    populations: np.ndarray        # str (n_ref,)
    snp_sites: np.ndarray          # int (n_var_snp,)
    indel_sites: np.ndarray        # int (n_var_indel,)
    indel_events: list[IndelEvent]
    snp_pool: np.ndarray           # float64 (n_var_snp, 4)
    indel_pool: np.ndarray         # float64 (n_var_indel, 2)
    snp_emissions: np.ndarray      # float64 (n_ref, n_var_snp, 4)
    indel_emissions: np.ndarray    # float64 (n_ref, n_var_indel, 2)
    prior: np.ndarray              # float64 (n_ref,)
    error: float

    @property
    def n_features(self) -> int:
        return int(len(self.snp_sites) + len(self.indel_sites))

    def query(self, query_source: EncodedSource | np.ndarray, *, exclude_populations=None) -> dict:
        """Evaluate exact marginal log-evidence and reference weights across all observed signals."""
        q = (dna_codes_to_encoded_source(query_source)
             if not isinstance(query_source, EncodedSource) else query_source)
        nq = q.n_materials
        nref = len(self.populations)
        excluded = [None] * nq if exclude_populations is None else list(exclude_populations)
        if len(excluded) != nq:
            raise ValueError('One exclusion population per query required')

        posterior = np.zeros((nq, nref), dtype=np.float64)
        evidence = np.full((nq, nref), np.nan, dtype=np.float64)
        overlap = np.zeros((nq, nref), dtype=int)
        resolved = np.zeros(nq, dtype=bool)

        # Precompute ref call indicators
        ref_snp_called = _INFORMATIVE4[self.snp_reference] if len(self.snp_sites) else np.zeros((nref, 0), bool)
        ref_ind_called = (self.indel_reference < 2) if len(self.indel_sites) else np.zeros((nref, 0), bool)

        # Precompute marginal emission probabilities for all 15 possible 4-bit IUPAC masks!
        # mask_emit4[r, j, mask] = sum_{b in mask} snp_emissions[r, j, b]
        if len(self.snp_sites):
            allowed4_f = _ALLOWED4.astype(np.float64)  # (16, 4)
            snp_emit_by_mask = np.einsum('rjb,mb->rjm', self.snp_emissions, allowed4_f, optimize=True)
            snp_pool_by_mask = np.einsum('jb,mb->jm', self.snp_pool, allowed4_f, optimize=True)
            log_snp_ratio = np.log(np.maximum(snp_emit_by_mask, 1e-300)) - np.log(np.maximum(snp_pool_by_mask, 1e-300))[None]

        if len(self.indel_sites):
            log_ind_ratio = np.log(np.maximum(self.indel_emissions, 1e-300)) - np.log(np.maximum(self.indel_pool, 1e-300))[None]

        q_snp = q.snp_masks[:, self.snp_sites] if len(self.snp_sites) else np.empty((nq, 0), np.uint8)
        q_ind = (q.indel_states[:, self.indel_sites]
                 if (len(self.indel_sites) and q.indel_states.shape[1] > int(self.indel_sites.max()))
                 else np.full((nq, len(self.indel_sites)), 2, np.uint8))

        for qi in range(nq):
            scores = np.zeros(nref, dtype=np.float64)
            shared = np.zeros(nref, dtype=int)
            n_avail = 0

            if len(self.snp_sites):
                avail_s = _INFORMATIVE4[q_snp[qi]]
                js = np.flatnonzero(avail_s)
                if len(js):
                    n_avail += len(js)
                    masks = q_snp[qi, js]
                    scores += log_snp_ratio[:, js, masks].sum(axis=1)
                    shared += ref_snp_called[:, js].sum(axis=1)

            if len(self.indel_sites):
                avail_d = q_ind[qi] < 2
                jd = np.flatnonzero(avail_d)
                if len(jd):
                    n_avail += len(jd)
                    states = q_ind[qi, jd]
                    scores += log_ind_ratio[:, jd, states].sum(axis=1)
                    shared += ref_ind_called[:, jd].sum(axis=1)

            permitted = np.ones(nref, dtype=bool) if excluded[qi] is None else (self.populations != str(excluded[qi]))
            permitted &= shared >= 2
            prior = self.prior * permitted
            if prior.sum() == 0 or n_avail == 0:
                continue
            prior /= prior.sum()
            logits = np.full(nref, -np.inf, dtype=np.float64)
            logits[permitted] = np.log(prior[permitted]) + scores[permitted]
            posterior[qi] = softmax(logits)
            evidence[qi] = np.where(permitted, scores, np.nan)
            overlap[qi] = shared
            resolved[qi] = True

        return dict(weights=posterior, log_evidence=evidence, overlap=overlap, known=resolved)


def fit_multisignal_connections(
    source: EncodedSource | np.ndarray,
    *,
    populations=None,
    reliable_snp: np.ndarray | None = None,
    reliable_indel: np.ndarray | None = None,
    error: float = 0.8,
) -> MultiSignalConnectionModel:
    """Fit a population-balanced multi-signal connection model (SNPs + IUPAC + SIC indels)."""
    enc = dna_codes_to_encoded_source(source) if not isinstance(source, EncodedSource) else source
    n = enc.n_materials
    if n < 2 or not (0.0 < error < 1.0):
        raise ValueError('Need at least two references and 0 < error < 1')
    groups = np.arange(n).astype(str) if populations is None else np.asarray(populations).astype(str)
    if groups.shape != (n,):
        raise ValueError('One population identity per material required')

    _, inverse, size = np.unique(groups, return_inverse=True, return_counts=True)
    mass = 1.0 / size[inverse]
    prior = mass / mass.sum()

    # 1. 4-state SNP + fractional IUPAC weights
    w_snp = _WEIGHTS4[enc.snp_masks]  # (n, L_snp, 4)
    c_snp = np.einsum('i,ijb->jb', mass, w_snp, optimize=True)
    snp_mask = np.ones(enc.n_snp_columns, dtype=bool) if reliable_snp is None else np.asarray(reliable_snp, dtype=bool)
    snp_sites = np.flatnonzero(snp_mask & ((c_snp > 1e-9).sum(axis=-1) > 1))
    cs = c_snp[snp_sites]
    snp_pool = (cs + 0.5) / (cs.sum(axis=-1, keepdims=True) + 2.0)
    snp_emit = np.broadcast_to(snp_pool, (n, *snp_pool.shape)).copy()
    if len(snp_sites):
        called_s = _INFORMATIVE4[enc.snp_masks[:, snp_sites]]
        ws_sub = _WEIGHTS4[enc.snp_masks[:, snp_sites]]
        snp_emit[called_s] = error * snp_emit[called_s] + (1.0 - error) * ws_sub[called_s]

    # 2. 2-state SIC Indel features (Beta(0.5, 0.5) Jeffreys prior)
    if enc.n_indel_features > 0:
        w_ind = _WEIGHTS2[enc.indel_states]  # (n, L_ind, 2)
        c_ind = np.einsum('i,ijb->jb', mass, w_ind, optimize=True)
        ind_mask = np.ones(enc.n_indel_features, dtype=bool) if reliable_indel is None else np.asarray(reliable_indel, dtype=bool)
        indel_sites = np.flatnonzero(ind_mask & ((c_ind > 1e-9).sum(axis=-1) > 1))
        ci = c_ind[indel_sites]
        indel_pool = (ci + 0.5) / (ci.sum(axis=-1, keepdims=True) + 1.0)
        indel_emit = np.broadcast_to(indel_pool, (n, *indel_pool.shape)).copy()
        if len(indel_sites):
            called_d = enc.indel_states[:, indel_sites] < 2
            wd_sub = _WEIGHTS2[enc.indel_states[:, indel_sites]]
            indel_emit[called_d] = error * indel_emit[called_d] + (1.0 - error) * wd_sub[called_d]
        kept_events = [enc.indel_events[j] for j in indel_sites.tolist()]
    else:
        indel_sites = np.empty(0, dtype=int)
        indel_pool = np.empty((0, 2), dtype=np.float64)
        indel_emit = np.empty((n, 0, 2), dtype=np.float64)
        kept_events = []

    return MultiSignalConnectionModel(
        snp_reference=enc.snp_masks[:, snp_sites].copy(),
        indel_reference=(enc.indel_states[:, indel_sites].copy()
                         if len(indel_sites) else np.empty((n, 0), dtype=np.uint8)),
        populations=groups.copy(),
        snp_sites=snp_sites,
        indel_sites=indel_sites,
        indel_events=kept_events,
        snp_pool=snp_pool,
        indel_pool=indel_pool,
        snp_emissions=snp_emit,
        indel_emissions=indel_emit,
        prior=prior,
        error=float(error),
    )


@dataclass
class MultiSignalUnit:
    members: np.ndarray            # bool (n,)
    known: np.ndarray              # bool (n,)
    feature_kinds: list[str]       # 'snp' or 'indel'
    feature_indices: np.ndarray    # index into snp_masks or indel_states
    feature_labels: list[str]
    gains: np.ndarray              # float64 (F,)
    foreground: list[np.ndarray]   # list of length-4 or length-2 prob vectors
    background: list[np.ndarray]
    score: float


def multisignal_signature_bounds(
    unit: MultiSignalUnit,
    encoded: EncodedSource,
    *,
    threshold: float = float(np.log(9.0)),
    min_calls: int = 2,
) -> dict:
    """Exact log-likelihood ratio interval over every allowed allele completion.

    For single bases (A/C/G/T) or definitive indel calls (0/1), lower == score == upper.
    For missing calls (?/N or unsequenced indel), [lower, upper] spans all K_j states.
    For 2-fold IUPAC calls (e.g. Y={C,T}), [lower, upper] is tightened strictly to {C,T},
    and sites where one allele favors foreground (LLR>0) and the other favors background
    (LLR<0) are explicitly recorded as heterozygous bridging witnesses.
    """
    n = encoded.n_materials
    score = np.zeros(n, dtype=np.float64)
    lower = np.zeros(n, dtype=np.float64)
    upper = np.zeros(n, dtype=np.float64)
    calls = np.zeros(n, dtype=int)
    bridging = [0] * n

    for kind, idx, fg, bg in zip(unit.feature_kinds, unit.feature_indices.tolist(), unit.foreground, unit.background):
        llr = np.log(np.maximum(fg, 1e-300) / np.maximum(bg, 1e-300))
        if kind == 'snp':
            mcol = encoded.snp_masks[:, idx]
            allowed = _ALLOWED4[mcol]  # (n, 4)
            is_called = _INFORMATIVE4[mcol]
            w = _WEIGHTS4[mcol]
            s_val = np.where(is_called, w @ llr, 0.0)
            masked_min = np.where(allowed, llr[None, :], np.inf).min(axis=1)
            masked_max = np.where(allowed, llr[None, :], -np.inf).max(axis=1)
            # Detect 2-allele heterozygous calls bridging positive and negative LLR
            is_bridge = (_CARD4[mcol] == 2) & (masked_min < -0.25) & (masked_max > 0.25)
            for bi in np.flatnonzero(is_bridge):
                bridging[int(bi)] += 1
        else:
            if idx < encoded.n_indel_features:
                icol = encoded.indel_states[:, idx]
            else:
                icol = np.full(n, 2, dtype=np.uint8)
            allowed = _ALLOWED2[icol]  # (n, 2)
            is_called = icol < 2
            w = _WEIGHTS2[icol]
            s_val = np.where(is_called, w @ llr, 0.0)
            masked_min = np.where(allowed, llr[None, :], np.inf).min(axis=1)
            masked_max = np.where(allowed, llr[None, :], -np.inf).max(axis=1)

        score += s_val
        lower += masked_min
        upper += masked_max
        calls += is_called.astype(int)

    eff_min = min(min_calls, len(unit.feature_kinds))
    return dict(
        score=score,
        lower=lower,
        upper=upper,
        calls=calls,
        bridging_sites=np.array(bridging, dtype=int),
        identified=(lower >= threshold) & (calls >= eff_min),
        compatible=(score >= threshold) & (lower < threshold) & (calls >= eff_min),
        excluded=(upper <= -threshold) & (calls >= eff_min),
    )


def _dirichlet_gain(fg_counts: np.ndarray, bg_counts: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Exact marginal Dirichlet-Multinomial log-Bayes factor for splitting fg vs bg."""
    k = fg_counts.shape[-1]
    a_sum = k * alpha
    def _int_ll(c):
        return gammaln(a_sum) - gammaln(c.sum(axis=-1) + a_sum) + (gammaln(c + alpha) - gammaln(alpha)).sum(axis=-1)
    return _int_ll(fg_counts) + _int_ll(bg_counts) - _int_ll(fg_counts + bg_counts)


def discover_multisignal_units(
    encoded: EncodedSource,
    *,
    snp_positions: np.ndarray | None = None,
    indel_positions: np.ndarray | None = None,
    max_sites: int = 8,
    max_components: int = 40,
    refine: bool = True,
) -> list[MultiSignalUnit]:
    """Discover overlapping multi-signal diagnostic units from SNPs + IUPAC + SIC indels."""
    n = encoded.n_materials
    if n < 4:
        return []
    s_pos = np.arange(encoded.n_snp_columns, dtype=int) if snp_positions is None else np.asarray(snp_positions, dtype=int)
    d_pos = np.arange(encoded.n_indel_features, dtype=int) if indel_positions is None else np.asarray(indel_positions, dtype=int)

    # Use unambiguous homozygous SNP calls (_CARD4 == 1) + clean SIC indels during core unit
    # discovery so contact-zone IUPAC heterozygotes do not single-linkage chain parental clades;
    # heterozygous bridging samples are then evaluated on full `encoded` via signature bounds.
    homo_masks = np.where(_CARD4[encoded.snp_masks] == 1, encoded.snp_masks, np.uint8(15))
    encoded_homo = EncodedSource(
        snp_masks=homo_masks,
        indel_states=encoded.indel_states,
        indel_events=encoded.indel_events,
        marker_spans=encoded.marker_spans,
        iupac_polymorphic_calls=[],
    )
    ws_all = _WEIGHTS4[homo_masks[:, s_pos]] if len(s_pos) else np.empty((n, 0, 4))
    s_active_local = np.flatnonzero((ws_all.sum(axis=0) >= 1.5).sum(axis=-1) >= 2) if len(s_pos) else np.empty(0, int)
    s_cols = s_pos[s_active_local]
    ws = ws_all[:, s_active_local]  # (n, Ms, 4)
    s_called = _INFORMATIVE4[homo_masks[:, s_cols]] if len(s_cols) else np.empty((n, 0), bool)

    wd_all = _WEIGHTS2[encoded.indel_states[:, d_pos]] if len(d_pos) else np.empty((n, 0, 2))
    d_active_local = np.flatnonzero((wd_all.sum(axis=0) >= 1.5).sum(axis=-1) >= 2) if len(d_pos) else np.empty(0, int)
    d_cols = d_pos[d_active_local]
    wd = wd_all[:, d_active_local]  # (n, Md, 2)
    d_called = (encoded.indel_states[:, d_cols] < 2) if len(d_cols) else np.empty((n, 0), bool)

    ms, md = len(s_cols), len(d_cols)
    if ms + md == 0:
        return []

    def _snp_label(col_idx: int) -> str:
        for mn, gs, ge in encoded.marker_spans:
            if gs <= col_idx < ge:
                return f'{mn}:{col_idx - gs + 1}'
        return f'pos:{col_idx + 1}'

    s_labels = [_snp_label(int(c)) for c in s_cols]
    d_labels = [encoded.indel_events[int(c)].label for c in d_cols]

    # Harvest candidate seeds from both single-SNP allele carriers and SIC indel carriers
    seeds: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}
    for j in range(ms):
        called = s_called[:, j]
        nc = int(called.sum())
        for b in range(4):
            mem = ws[:, j, b] >= 0.5
            if 2 <= int(mem.sum()) <= nc / 2 and int((called & ~mem).sum()) >= 2:
                seeds.setdefault((np.packbits(mem).tobytes(), np.packbits(called).tobytes()), (mem, called))
    for j in range(md):
        called = d_called[:, j]
        nc = int(called.sum())
        for b in (1, 0):
            mem = wd[:, j, b] >= 0.5
            if 2 <= int(mem.sum()) <= nc / 2 and int((called & ~mem).sum()) >= 2:
                seeds.setdefault((np.packbits(mem).tobytes(), np.packbits(called).tobytes()), (mem, called))

    def _fingerprint(mem: np.ndarray, known: np.ndarray) -> MultiSignalUnit | None:
        mem = mem & known
        out_known = (~mem) & known
        if int(mem.sum()) < 2 or int(out_known.sum()) < 2:
            return None

        cand_gains = []
        cand_meta = []

        if ms > 0:
            fg_s = ws[mem].sum(axis=0)
            bg_s = ws[out_known].sum(axis=0)
            nf_s, nb_s = fg_s.sum(axis=-1), bg_s.sum(axis=-1)
            g_s = _dirichlet_gain(fg_s, bg_s, alpha=0.5)
            p_s = (fg_s + 0.5) / (nf_s[:, None] + 2.0)
            q_s = (bg_s + 0.5) / (nb_s[:, None] + 2.0)
            valid_s = (nf_s >= 2.0) & (nb_s >= 2.0) & ((p_s - q_s).max(axis=-1) >= 0.35) & (g_s > 0.0)
            for j in np.flatnonzero(valid_s):
                cand_gains.append(float(g_s[j]))
                cand_meta.append(('snp', int(s_cols[j]), s_labels[j], p_s[j], q_s[j]))

        if md > 0:
            fg_d = wd[mem].sum(axis=0)
            bg_d = wd[out_known].sum(axis=0)
            nf_d, nb_d = fg_d.sum(axis=-1), bg_d.sum(axis=-1)
            g_d = _dirichlet_gain(fg_d, bg_d, alpha=0.5)
            p_d = (fg_d + 0.5) / (nf_d[:, None] + 1.0)
            q_d = (bg_d + 0.5) / (nb_d[:, None] + 1.0)
            valid_d = (nf_d >= 2.0) & (nb_d >= 2.0) & ((p_d - q_d).max(axis=-1) >= 0.35) & (g_d > 0.0)
            for j in np.flatnonzero(valid_d):
                cand_gains.append(float(g_d[j]))
                cand_meta.append(('indel', int(d_cols[j]), d_labels[j], p_d[j], q_d[j]))

        if len(cand_gains) < 2:
            return None
        gains_arr = np.array(cand_gains, dtype=np.float64)
        order = np.argsort(-gains_arr, kind='stable')[:max_sites]
        chosen = [cand_meta[i] for i in order]
        g_top = gains_arr[order]
        return MultiSignalUnit(
            members=mem.copy(),
            known=known.copy(),
            feature_kinds=[c[0] for c in chosen],
            feature_indices=np.array([c[1] for c in chosen], dtype=int),
            feature_labels=[c[2] for c in chosen],
            gains=g_top,
            foreground=[c[3] for c in chosen],
            background=[c[4] for c in chosen],
            score=float(g_top.sum()),
        )

    def _predict_decision(u: MultiSignalUnit) -> tuple[np.ndarray, np.ndarray]:
        thr = float(np.log(9.0))
        b = multisignal_signature_bounds(u, encoded_homo, threshold=thr, min_calls=2)
        # Match Component.predict(budget=max_sites, min_calls=2) decision threshold ln(9) during refinement
        pos = (b['score'] >= thr) & (b['calls'] >= 2)
        neg = (b['score'] <= -thr) & (b['calls'] >= 2)
        return pos, (pos | neg)

    candidates: list[MultiSignalUnit] = []
    for mem, known in seeds.values():
        model = _fingerprint(mem, known)
        if model is None:
            continue
        if refine:
            for _ in range(8):
                mem2, known2 = _predict_decision(model)
                if int(mem2.sum()) > n / 2:
                    model = None
                    break
                if np.array_equal(mem2, model.members) and np.array_equal(known2, model.known):
                    break
                model = _fingerprint(mem2, known2)
                if model is None:
                    break
            else:
                model = None
        if model is not None:
            candidates.append(model)

    candidates.sort(key=lambda c: (-c.score, tuple(np.flatnonzero(c.members))))
    result: list[MultiSignalUnit] = []
    for c in candidates:
        if any(int((c.members & d.members).sum()) / max(1, int((c.members | d.members).sum())) >= 0.8 for d in result):
            continue
        result.append(c)
        if len(result) >= max_components:
            break
    return result


def build_multisignal_atlas(
    sources: dict[str, EncodedSource],
    ids: list[str],
    *,
    populations=None,
    sampling_blocks=None,
    replicates: int = 64,
    seed: int = 871106,
    minimum_bases: int = 20,
    progress=None,
) -> dict:
    """Build a multi-signal ROEF atlas with whole-block holdout refits and exact bounds."""
    ids = list(map(str, ids))
    n = len(ids)
    if len(set(ids)) != n:
        raise ValueError('Unique material IDs required')
    groups = np.array(ids if populations is None else populations).astype(str)
    sampling = groups.copy() if sampling_blocks is None else np.asarray(sampling_blocks).astype(str)
    if any(len(set(sampling[groups == g])) != 1 for g in np.unique(groups)):
        raise ValueError('Every identity must belong to exactly one sampling block')

    result = dict(
        ids=ids,
        populations=groups.tolist(),
        sampling_blocks=sampling.tolist(),
        sources={},
        taxonomy_input=False,
        observation_model='multisignal_iupac_sic_indel',
        replicates=replicates,
        scope='Multi-signal source connections (SNPs + IUPAC ambiguity + SIC indels) and reproducible overlapping units',
    )
    rng = np.random.default_rng(seed)

    for source_name, enc in sources.items():
        if enc.n_materials != n:
            raise ValueError('Sources must share material rows')
        active = np.flatnonzero(enc.observed_base_counts() >= minimum_bases)
        if len(active) < 4:
            result['sources'][source_name] = dict(active=active.tolist(), edges=[], units=[], status='too_few_observations')
            continue

        enc_a = subset_encoded_source(enc, active)
        g = groups[active]
        sample = sampling[active]
        pops = np.unique(sample)
        if len(pops) < 4:
            result['sources'][source_name] = dict(active=active.tolist(), edges=[], units=[], status='too_few_population_blocks')
            continue

        model = fit_multisignal_connections(enc_a, populations=g)
        prediction = model.query(enc_a, exclude_populations=g)
        scores = prediction['log_evidence']
        base_sets = []
        unresolved = []
        lifts = []
        for i in range(len(active)):
            comparable = (g != g[i]) & (prediction['overlap'][i] >= 2) & np.isfinite(scores[i])
            chosen, tied, lift = informative_neighbors(scores[i], model.prior, comparable)
            chosen = chosen[scores[i, chosen] > 0]
            base_sets.append(chosen)
            lifts.append(lift)
            if not len(chosen):
                unresolved.append(dict(
                    query=int(active[i]),
                    references=active[tied].tolist(),
                    maximum_lift=float(lift.max()) if len(lift) else 0.0,
                    reason='insufficient_discrimination',
                ))

        # Representative-per-provenance-identity discovery, then exact bounds on all observations
        reps = np.array([
            max(np.flatnonzero(g == grp), key=lambda i: int(enc_a.observed_base_counts()[i]))
            for grp in np.unique(g)
        ], dtype=int)
        rep_units = discover_multisignal_units(subset_encoded_source(enc_a, reps), max_components=40, refine=True)
        candidates: list[MultiSignalUnit] = []
        for cu in rep_units:
            b = multisignal_signature_bounds(cu, enc_a)
            mem_proj = b['identified']
            if len(np.unique(g[mem_proj])) < 2:
                continue
            if any(
                int((mem_proj & d.members).sum()) / max(1, int((mem_proj | d.members).sum())) >= 0.80
                for d in candidates
            ):
                continue
            candidates.append(MultiSignalUnit(
                members=mem_proj,
                known=mem_proj | b['excluded'],
                feature_kinds=cu.feature_kinds,
                feature_indices=cu.feature_indices,
                feature_labels=cu.feature_labels,
                gains=cu.gains,
                foreground=cu.foreground,
                background=cu.background,
                score=cu.score,
            ))

        unit_hits = np.zeros(len(candidates), dtype=float)
        unit_eligible = np.zeros(len(candidates), dtype=int)
        member_hits = np.zeros((len(candidates), len(active)), dtype=float)
        member_eligible = np.zeros((len(candidates), len(active)), dtype=int)
        edge_hits = np.zeros((len(active), len(active)), dtype=int)
        edge_eligible = np.zeros_like(edge_hits)
        heldout = []
        folds = []

        for rep in range(replicates):
            trpop = rng.choice(pops, max(3, int(0.8 * len(pops))), replace=False)
            train = np.flatnonzero(np.isin(sample, trpop))
            test = np.flatnonzero(~np.isin(sample, trpop))
            folds.append(dict(rep=rep, train=active[train].tolist(), test=active[test].tolist()))

            snp_cols = np.arange(enc_a.n_snp_columns, dtype=int)
            if len(snp_cols) > 1:
                snp_cols = np.sort(rng.choice(snp_cols, max(2, int(0.8 * len(snp_cols))), replace=False))
            snp_mask = np.zeros(enc_a.n_snp_columns, dtype=bool)
            snp_mask[snp_cols] = True

            ind_cols = np.arange(enc_a.n_indel_features, dtype=int)
            ind_mask = np.ones(enc_a.n_indel_features, dtype=bool)
            if len(ind_cols) > 2:
                kept_d = np.sort(rng.choice(ind_cols, max(1, int(0.8 * len(ind_cols))), replace=False))
                ind_mask[:] = False
                ind_mask[kept_d] = True
            else:
                kept_d = ind_cols

            # Strictly mask out any indel that is invariant on train rows (zero test leakage!)
            if enc_a.n_indel_features > 0:
                tr_ind = enc_a.indel_states[train]
                tr_poly = ((tr_ind == 0).any(axis=0)) & ((tr_ind == 1).any(axis=0))
                ind_mask &= tr_poly
                kept_d = np.flatnonzero(ind_mask)

            enc_train = subset_encoded_source(enc_a, train)
            enc_test = subset_encoded_source(enc_a, test)
            m_fold = fit_multisignal_connections(
                enc_train, populations=g[train], reliable_snp=snp_mask, reliable_indel=ind_mask
            )
            pred = m_fold.query(enc_test)
            for qi, i in enumerate(test):
                eligible = (pred['overlap'][qi] >= 2) & np.isfinite(pred['log_evidence'][qi])
                edge_eligible[i, train[eligible]] += 1
                chosen, _, _ = informative_neighbors(
                    pred['log_evidence'][qi], m_fold.prior, eligible
                )
                chosen = chosen[pred['log_evidence'][qi, chosen] > 0]
                edge_hits[i, train[chosen]] += 1
                best = top_set(pred['log_evidence'][qi], eligible, k=1)
                heldout.append(dict(
                    rep=rep,
                    query=int(active[i]),
                    references=active[train[best]].tolist(),
                    max_score=float(np.max(pred['log_evidence'][qi, eligible])) if eligible.any() else None,
                ))

            # Refit units on held-in population representatives
            g_tr = g[train]
            reps_tr = np.array([
                max(np.flatnonzero(g_tr == grp), key=lambda idx_l: int(enc_train.observed_base_counts()[idx_l]))
                for grp in np.unique(g_tr)
            ], dtype=int)
            found_rep = discover_multisignal_units(
                subset_encoded_source(enc_train, reps_tr),
                snp_positions=snp_cols,
                indel_positions=kept_d,
                max_components=40,
                refine=True,
            )
            found = []
            for d_u in found_rep:
                bd = multisignal_signature_bounds(d_u, enc_train)
                if len(np.unique(g_tr[bd['identified']])) >= 2:
                    found.append((bd['identified'], bd['identified'] | bd['excluded']))

            for ci, c in enumerate(candidates):
                target = c.members[train]
                known = c.known[train]
                if int((target & known).sum()) < 2 or int(((~target) & known).sum()) < 2:
                    continue
                unit_eligible[ci] += 1
                member_eligible[ci, train] += 1
                best_j = 0.0
                best_dm = None
                for dm, dk in found:
                    j_val = int((target & dm & known & dk).sum()) / max(1, int(((target | dm) & known & dk).sum()))
                    if j_val > best_j:
                        best_j = j_val
                        best_dm = dm
                unit_hits[ci] += best_j >= 0.75
                if best_j >= 0.50 and best_dm is not None:
                    member_hits[ci, train[best_dm]] += 1.0

            if progress and (rep + 1) % 16 == 0:
                progress(f'{source_name}: {rep + 1}/{replicates} multisignal refits')

        # Assemble edges with positive SNP + Indel feature attributions
        edges = []
        allowed4_f = _ALLOWED4.astype(np.float64)
        for i, neighbors in enumerate(base_sets):
            for j in neighbors:
                feats = []
                if len(model.snp_sites):
                    q_ms = enc_a.snp_masks[i, model.snp_sites]
                    r_ms = enc_a.snp_masks[j, model.snp_sites]
                    shared_s = np.flatnonzero(_INFORMATIVE4[q_ms] & _INFORMATIVE4[r_ms])
                    if len(shared_s):
                        qm = q_ms[shared_s]
                        p_emit = (model.snp_emissions[j, shared_s] * allowed4_f[qm]).sum(axis=-1)
                        p_pool = (model.snp_pool[shared_s] * allowed4_f[qm]).sum(axis=-1)
                        delta_s = np.log(np.maximum(p_emit, 1e-300)) - np.log(np.maximum(p_pool, 1e-300))
                        for z in np.flatnonzero(delta_s > 0):
                            col0 = int(model.snp_sites[shared_s[z]])
                            feats.append(dict(
                                kind='snp',
                                column_0based=col0,
                                state=BIT_TO_IUPAC.get(int(qm[z]), '?'),
                                contribution=float(delta_s[z]),
                            ))
                if len(model.indel_sites):
                    q_id = enc_a.indel_states[i, model.indel_sites]
                    r_id = enc_a.indel_states[j, model.indel_sites]
                    shared_d = np.flatnonzero((q_id < 2) & (r_id < 2))
                    if len(shared_d):
                        qs = q_id[shared_d]
                        delta_d = (np.log(np.maximum(model.indel_emissions[j, shared_d, qs], 1e-300))
                                   - np.log(np.maximum(model.indel_pool[shared_d, qs], 1e-300)))
                        for z in np.flatnonzero(delta_d > 0):
                            ev = model.indel_events[int(shared_d[z])]
                            feats.append(dict(
                                kind='indel',
                                label=ev.label,
                                column_0based=int(ev.global_start_0based),
                                state='present' if int(qs[z]) == 1 else 'absent',
                                contribution=float(delta_d[z]),
                            ))
                feats.sort(key=lambda f: -f['contribution'])
                count = int(edge_eligible[i, j])
                hits = int(edge_hits[i, j])
                edges.append(dict(
                    a=int(active[i]),
                    b=int(active[j]),
                    source=source_name,
                    score=float(scores[i, j]),
                    shared_variable_sites=int(prediction['overlap'][i, j]),
                    relative_enrichment=float(lifts[i][j]),
                    positive_features=feats[:8],
                    reciprocal=bool(i in base_sets[j]),
                    hits=hits,
                    eligible=count,
                    stability=hits / count if count else None,
                    status='repeatable' if count >= 8 and hits / count >= 0.8 else 'candidate',
                ))

        units = []
        for k, c in enumerate(candidates):
            count = int(unit_eligible[k])
            rate = float(unit_hits[k] / count) if count else None
            bounds = multisignal_signature_bounds(c, enc_a)
            mem_mask = c.members
            out_mask = ~c.members
            feat_records = []
            for fk, fi, fl, fg, bg, gn in zip(
                c.feature_kinds, c.feature_indices.tolist(), c.feature_labels,
                c.foreground, c.background, c.gains.tolist()
            ):
                if fk == 'snp':
                    dom = 'ACGT'[int(np.argmax(fg - bg))]
                    mcol = enc_a.snp_masks[:, int(fi)]
                    fg_w = _WEIGHTS4[mcol[mem_mask]].sum(axis=0)
                    bg_w = _WEIGHTS4[mcol[out_mask]].sum(axis=0)
                    fg_tot_w = float(fg_w.sum())
                    bg_tot_w = float(bg_w.sum())
                    emp_fg = (fg_w / fg_tot_w).tolist() if fg_tot_w > 0 else fg.tolist()
                    emp_bg = (bg_w / bg_tot_w).tolist() if bg_tot_w > 0 else bg.tolist()
                    fg_cnt = [int((mcol[mem_mask] == (1 << b)).sum()) for b in range(4)]
                    bg_cnt = [int((mcol[out_mask] == (1 << b)).sum()) for b in range(4)]
                    fg_tot = int(_INFORMATIVE4[mcol[mem_mask]].sum())
                    bg_tot = int(_INFORMATIVE4[mcol[out_mask]].sum())
                else:
                    dom = 'indel_present' if fg[1] > bg[1] else 'indel_absent'
                    icol = enc_a.indel_states[:, int(fi)]
                    fg_cnt = [int((icol[mem_mask] == 0).sum()), int((icol[mem_mask] == 1).sum())]
                    bg_cnt = [int((icol[out_mask] == 0).sum()), int((icol[out_mask] == 1).sum())]
                    fg_tot = fg_cnt[0] + fg_cnt[1]
                    bg_tot = bg_cnt[0] + bg_cnt[1]
                    emp_fg = [fg_cnt[0] / fg_tot, fg_cnt[1] / fg_tot] if fg_tot > 0 else fg.tolist()
                    emp_bg = [bg_cnt[0] / bg_tot, bg_cnt[1] / bg_tot] if bg_tot > 0 else bg.tolist()
                feat_records.append(dict(
                    kind=fk,
                    index=int(fi),
                    label=fl,
                    state=dom,
                    gain=float(gn),
                    foreground=fg.tolist(),
                    background=bg.tolist(),
                    empirical_foreground=emp_fg,
                    empirical_background=emp_bg,
                    fg_counts=fg_cnt,
                    bg_counts=bg_cnt,
                    fg_total=fg_tot,
                    bg_total=bg_tot,
                ))
            mem_local_idx = np.flatnonzero(c.members)
            mem_stabs = [
                round(float(member_hits[k, li] / member_eligible[k, li]), 4)
                if member_eligible[k, li] > 0 else None
                for li in mem_local_idx.tolist()
            ]
            bridging_mats = [int(active[i]) for i in np.flatnonzero(bounds['bridging_sites'] > 0)]
            units.append(dict(
                id=f'{source_name}-U{k + 1:02d}',
                source=source_name,
                members=active[c.members].tolist(),
                member_stabilities=mem_stabs,
                compatible_members=active[bounds['compatible']].tolist(),
                bridging_heterozygotes=bridging_mats,
                known=active[c.known].tolist(),
                population_count=int(len(np.unique(g[c.members]))),
                features=feat_records,
                indel_feature_count=int(sum(1 for fk in c.feature_kinds if fk == 'indel')),
                snp_feature_count=int(sum(1 for fk in c.feature_kinds if fk == 'snp')),
                score=float(c.score),
                eligible=count,
                stability=rate,
                status='repeatable' if count >= 8 and rate is not None and rate >= 0.8 else 'candidate',
            ))

        # Map polymorphic IUPAC calls back to global material indices
        iupac_global = [
            dict(rec, material=int(rec['material'])) for rec in enc.iupac_polymorphic_calls
        ]
        result['sources'][source_name] = dict(
            active=active.tolist(),
            variable_snp_sites=int(len(model.snp_sites)),
            variable_indel_sites=int(len(model.indel_sites)),
            total_variable_features=int(model.n_features),
            polymorphic_iupac_calls=len(iupac_global),
            iupac_records=iupac_global,
            indel_events=[dict(marker=e.marker, start_1based=e.start_0based + 1,
                               end_1based=e.end_0based, length=e.length, label=e.label)
                          for e in model.indel_events],
            edges=edges,
            unresolved=unresolved,
            units=units,
            heldout=heldout,
            folds=folds,
            status='fitted',
        )

    result['all_materials_retained'] = n
    return result
