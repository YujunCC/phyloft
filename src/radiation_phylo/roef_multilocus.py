"""Multi-locus (K >> 2) ROEF factor decomposition and ILS-vs-reticulation attribution.

Scales overlapping evolutionary factor discovery from K=2 Sanger sources to
hundreds or thousands of independent genomic loci without collapsing reticulate
signals into a single tree and without exponential network-likelihood blowup:

1. At each independent locus l, constructs a population-balanced Jukes-Cantor
   distance matrix and resolves an unrooted Neighbor-Joining genealogy, collapsing
   near-zero internal branches (four-point net separation <= 0.5 / L_eff) into
   polytomies so uninformative loci never inject random tie-breaking splits.
2. Harvests all replicated splits/clades across K loci, retaining strictly
   overlapping discordant factors alongside the maximum-concordance compatible
   primary backbone, with bounded ROEF multi-locus scores and locus bootstrap rates.
3. For every strictly overlapping pair of primary and secondary factors, extracts
   their four non-empty Venn quadrants (Q11, Q10, Q01, Q00) and applies an exact
   two-sided Binomial quartet-symmetry test (Allman, Degnan & Rhodes 2011) with
   Holm-Bonferroni FWER control across independent loci to separate symmetric
   Incomplete Lineage Sorting (ILS) from asymmetric reticulate hybridization or
   introgression, outputting focal 4-group panels ready for `phyloft history`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.stats import binomtest


def _roef_bounded_channel(t: np.ndarray | float, eps: float = 0.1) -> np.ndarray | float:
    """Bounded ROEF source-deviation log-odds channel in [-ln((1-eps)/eps), +ln((1-eps)/eps)]."""
    arr = np.asarray(t, dtype=np.float64)
    # Numerically stable evaluation of log((1-eps)*exp(t) + eps) - log((1-eps) + eps*exp(t))
    c = np.clip(arr, -40.0, 40.0)
    et = np.exp(c)
    val = np.log((1.0 - eps) * et + eps) - np.log((1.0 - eps) + eps * et)
    return float(val) if np.ndim(t) == 0 else val


def _population_consensus_matrix(dna: np.ndarray, pop_indices: list[np.ndarray]) -> np.ndarray:
    """Represent each population at one locus by its best-covered observed row."""
    P = len(pop_indices)
    L = dna.shape[1]
    out = np.full((P, L), 4, dtype=np.uint8)
    called_counts = (dna < 4).sum(axis=1)
    for p_i, rows in enumerate(pop_indices):
        best = rows[int(np.argmax(called_counts[rows]))]
        out[p_i] = dna[best]
    return out


def _pairwise_jc_distance(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pairwise Jukes-Cantor distance and shared-site overlap on (k, L) matrix."""
    valid = x < 4  # (k, L)
    # One-hot (k, L, 4)
    oh = np.stack([(x == b) & valid for b in range(4)], axis=-1).astype(np.float64)
    vf = valid.astype(np.float64)
    overlap = vf @ vf.T  # (k, k)
    matches = np.einsum('ilb,jlb->ij', oh, oh, optimize=True)
    p_diff = np.divide(overlap - matches, np.maximum(overlap, 1.0))
    # Cap p_diff at 0.74 for finite JC69 transformation
    p_capped = np.minimum(np.maximum(p_diff, 0.0), 0.74)
    jc = -0.75 * np.log(1.0 - (4.0 / 3.0) * p_capped)
    # Fallback penalty when two rows share < 10 sites
    no_ov = overlap < 10
    if no_ov.any():
        max_d = float(jc[~no_ov].max()) if (~no_ov).any() else 0.5
        jc = np.where(no_ov, max_d + 0.25, jc)
    np.fill_diagonal(jc, 0.0)
    return jc, overlap


def _nj_resolved_splits(dist: np.ndarray, overlap: np.ndarray, active_pops: np.ndarray, total_pops: int) -> list[tuple[frozenset[int], frozenset[int], float]]:
    """Fast Neighbor-Joining returning non-trivial splits (A, B, net_branch_len) with positive length.

    Internal branches whose NJ branch length is <= 0.5 / median_overlap are collapsed
    as unresolved polytomies so zero-mutation star genealogies never emit random splits.
    """
    k = len(active_pops)
    if k < 4:
        return []

    med_ov = float(np.median(overlap[np.triu_indices(k, 1)])) if k > 1 else 100.0
    min_branch = 0.5 / max(med_ov, 20.0)

    D = dist.astype(np.float64).copy()
    clusters: list[frozenset[int]] = [frozenset([int(active_pops[i])]) for i in range(k)]
    alive = list(range(k))
    all_set = frozenset(int(p) for p in active_pops)
    internal_splits: list[tuple[frozenset[int], frozenset[int], float]] = []

    while len(alive) > 3:
        m = len(alive)
        sub = D[np.ix_(alive, alive)]
        r = sub.sum(axis=1)
        Q = (m - 2) * sub - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        flat_idx = int(np.argmin(Q))
        ui, vi = divmod(flat_idx, m)
        if ui > vi:
            ui, vi = vi, ui
        u, v = alive[ui], alive[vi]

        # Limb lengths
        duv = D[u, v]
        lu = 0.5 * duv + (r[ui] - r[vi]) / (2.0 * (m - 2))
        lv = duv - lu

        # Record any already-merged cluster u or v as an internal edge of length lu / lv
        for node_idx, blen in ((u, lu), (v, lv)):
            cl = clusters[node_idx]
            comp = all_set - cl
            if len(cl) >= 2 and len(comp) >= 2 and blen > min_branch:
                internal_splits.append((cl, comp, float(blen)))

        new_cl = clusters[u] | clusters[v]
        # Update distances from new node (reusing slot u, removing vi)
        rem = [idx for t, idx in enumerate(alive) if t not in (ui, vi)]
        for w in rem:
            d_nw = 0.5 * (D[u, w] + D[v, w] - duv)
            D[u, w] = D[w, u] = max(0.0, d_nw)
        clusters[u] = new_cl
        alive.pop(vi)

    # Final 3 active clusters around the unrooted center
    if len(alive) == 3:
        u, v, w = alive
        lu = 0.5 * (D[u, v] + D[u, w] - D[v, w])
        lv = 0.5 * (D[u, v] + D[v, w] - D[u, w])
        lw = 0.5 * (D[u, w] + D[v, w] - D[u, v])
        for node_idx, blen in ((u, lu), (v, lv), (w, lw)):
            cl = clusters[node_idx]
            comp = all_set - cl
            if len(cl) >= 2 and len(comp) >= 2 and blen > min_branch:
                internal_splits.append((cl, comp, float(blen)))

    # Deduplicate canonical splits within this locus
    seen = {}
    for a, b, blen in internal_splits:
        key = (a, b) if min(a) < min(b) else (b, a)
        if key not in seen or blen > seen[key]:
            seen[key] = blen
    return [(k0, k1, bl) for (k0, k1), bl in seen.items()]


def _canonicalize_global_split(
    side_a: frozenset[int],
    side_b: frozenset[int],
    outgroup_idx: int | None,
) -> tuple[frozenset[int], frozenset[int]]:
    """Orient a global split so `foreground` excludes outgroup (if given) or is the smaller side."""
    if outgroup_idx is not None:
        if outgroup_idx in side_b:
            return side_a, side_b
        return side_b, side_a
    if len(side_a) < len(side_b):
        return side_a, side_b
    if len(side_b) < len(side_a):
        return side_b, side_a
    return (side_a, side_b) if min(side_a) < min(side_b) else (side_b, side_a)


def _splits_incompatible(a1: frozenset[int], b1: frozenset[int], a2: frozenset[int], b2: frozenset[int]) -> bool:
    """Two splits on a shared leaf universe are incompatible iff all four Venn quadrants are nonempty."""
    return bool(a1 & a2) and bool(a1 & b2) and bool(b1 & a2) and bool(b1 & b2)


@dataclass
class MultiLocusFactor:
    id: str
    foreground_pops: list[str]
    background_pops: list[str]
    foreground_indices: list[int]
    eligible_loci: int
    support_loci: int
    conflict_loci: int
    unresolved_loci: int
    gcf: float
    resolved_gcf: float
    roef_score: float
    bootstrap_support: float
    in_primary_backbone: bool
    overlapping_factors: list[str]


def discover_multilocus_roef(
    regions: list[np.ndarray],
    ids: list[str],
    *,
    populations=None,
    outgroup: str | None = None,
    minimum_bases: int = 20,
    min_support_loci: int = 3,
    min_gcf: float = 0.05,
    bootstrap_replicates: int = 200,
    alpha_fwer: float = 0.05,
    seed: int = 20261220,
) -> dict:
    """Discover replicated overlapping evolutionary factors and test ILS vs reticulation across K loci."""
    if not regions:
        raise ValueError('At least one genomic region/locus matrix is required')
    ids = list(map(str, ids))
    n = len(ids)
    pops_arr = np.array(ids if populations is None else populations, dtype=str)
    if pops_arr.shape != (n,):
        raise ValueError('populations must match ids length')

    # Preserve deterministic population order
    unique_pops: list[str] = []
    pop_to_rows: dict[str, list[int]] = {}
    for i, p in enumerate(pops_arr.tolist()):
        if p not in pop_to_rows:
            unique_pops.append(p)
            pop_to_rows[p] = []
        pop_to_rows[p].append(i)
    P = len(unique_pops)
    if P < 4:
        raise ValueError('Multi-locus ROEF requires at least 4 distinct populations')
    pop_row_arrays = [np.array(pop_to_rows[p], dtype=int) for p in unique_pops]

    outgroup_idx: int | None = None
    if outgroup is not None:
        if outgroup in unique_pops:
            outgroup_idx = unique_pops.index(outgroup)
        elif outgroup in ids:
            outgroup_idx = unique_pops.index(str(pops_arr[ids.index(outgroup)]))
        else:
            raise ValueError(f'Unknown outgroup: {outgroup}')

    K = len(regions)
    locus_observed: list[frozenset[int]] = []
    locus_splits: list[list[tuple[frozenset[int], frozenset[int], float]]] = []
    locus_full_dists: list[np.ndarray | None] = []
    locus_eff_lengths: np.ndarray = np.zeros(K, dtype=np.float64)

    # 1. Per-locus fast NJ genealogy & positive-branch split extraction
    full_split_counts: dict[tuple[frozenset[int], frozenset[int]], int] = {}
    all_pops_set = frozenset(range(P))

    for l_idx, reg in enumerate(regions):
        x_mat = np.asarray(reg, dtype=np.uint8)
        if x_mat.ndim != 2 or x_mat.shape[0] != n:
            raise ValueError(f'Region {l_idx}: expected shape ({n}, L)')
        pop_dna = _population_consensus_matrix(x_mat, pop_row_arrays)
        called = (pop_dna < 4).sum(axis=1)
        act = np.flatnonzero(called >= minimum_bases)
        obs_set = frozenset(int(i) for i in act.tolist())
        locus_observed.append(obs_set)
        if len(act) < 4:
            locus_splits.append([])
            locus_full_dists.append(None)
            continue

        dist, ov = _pairwise_jc_distance(pop_dna[act])
        full_d = np.full((P, P), np.nan, dtype=np.float64)
        full_d[np.ix_(act, act)] = dist
        locus_full_dists.append(full_d)
        med_ov = float(np.median(ov[np.triu_indices(len(act), 1)]))
        locus_eff_lengths[l_idx] = med_ov
        sp_list = _nj_resolved_splits(dist, ov, act, P)
        locus_splits.append(sp_list)

        # Harvest full-taxon candidate splits directly; for partial-taxon loci,
        # full candidates are matched by restriction below, and if many loci are partial,
        # we also lift partial splits when needed.
        if len(obs_set) == P:
            for a, b, _ in sp_list:
                fg, bg = _canonicalize_global_split(a, b, outgroup_idx)
                full_split_counts[(fg, bg)] = full_split_counts.get((fg, bg), 0) + 1

    # If partial missingness prevented full-taxon loci from populating candidates,
    # synthesize global candidate splits via spectral / average-distance clustering across loci
    if len(full_split_counts) < 2 * P:
        sum_dist = np.zeros((P, P), dtype=np.float64)
        cnt_dist = np.zeros((P, P), dtype=np.float64)
        for l_idx, reg in enumerate(regions):
            obs = sorted(locus_observed[l_idx])
            if len(obs) < 4:
                continue
            pop_dna = _population_consensus_matrix(np.asarray(reg, dtype=np.uint8), pop_row_arrays)
            d_sub, _ = _pairwise_jc_distance(pop_dna[obs])
            ix = np.ix_(obs, obs)
            sum_dist[ix] += d_sub
            cnt_dist[ix] += 1.0
        avg_d = np.divide(sum_dist, np.maximum(cnt_dist, 1.0))
        np.fill_diagonal(avg_d, 0.0)
        syn_splits = _nj_resolved_splits(avg_d, np.full((P, P), 250.0), np.arange(P), P)
        for a, b, _ in syn_splits:
            fg, bg = _canonicalize_global_split(a, b, outgroup_idx)
            full_split_counts.setdefault((fg, bg), 1)
        # Also test single-taxon transfers (1-SPR / reticulate transfers) around syn_splits
        base_cands = list(full_split_counts.keys())
        for fg, bg in base_cands:
            if len(fg) >= 2 and len(bg) >= 3:
                for p_move in bg:
                    if p_move == outgroup_idx:
                        continue
                    fg2 = fg | frozenset([p_move])
                    bg2 = bg - frozenset([p_move])
                    if len(fg2) >= 2 and len(bg2) >= 2:
                        c_fg, c_bg = _canonicalize_global_split(fg2, bg2, outgroup_idx)
                        full_split_counts.setdefault((c_fg, c_bg), 0)

    # Keep candidate splits that appear at least min(2, min_support_loci) times (or synthesized)
    raw_candidates = [
        (fg, bg) for (fg, bg), cnt in sorted(full_split_counts.items(), key=lambda kv: (-kv[1], sorted(kv[0][0])))
        if cnt >= max(1, min_support_loci - 1) or len(full_split_counts) <= 64
    ][:200]

    # 2. Score every candidate factor across all K loci (handling partial missingness cleanly!)
    n_cand = len(raw_candidates)
    support_mat = np.zeros((n_cand, K), dtype=bool)
    conflict_mat = np.zeros((n_cand, K), dtype=bool)
    eligible_mat = np.zeros((n_cand, K), dtype=bool)
    roef_mat = np.zeros((n_cand, K), dtype=np.float64)

    for l_idx in range(K):
        obs = locus_observed[l_idx]
        if len(obs) < 4:
            continue
        sp_l = locus_splits[l_idx]
        sp_lookup: dict[tuple[frozenset[int], frozenset[int]], float] = {}
        for a, b, bl in sp_l:
            k_ab = (a, b) if min(a) < min(b) else (b, a)
            sp_lookup[k_ab] = bl
        eff_L = max(locus_eff_lengths[l_idx], 50.0)

        for c_idx, (fg, bg) in enumerate(raw_candidates):
            fg_o = fg & obs
            bg_o = bg & obs
            if len(fg_o) < 2 or len(bg_o) < 2:
                continue
            eligible_mat[c_idx, l_idx] = True
            k_cand = (fg_o, bg_o) if min(fg_o) < min(bg_o) else (bg_o, fg_o)
            if k_cand in sp_lookup:
                support_mat[c_idx, l_idx] = True
                # Approximate excess substitutions supporting the split -> bounded ROEF log-odds
                est_muts = sp_lookup[k_cand] * eff_L
                roef_mat[c_idx, l_idx] = float(_roef_bounded_channel(1.5 * est_muts, eps=0.1))
            else:
                # Check if any resolved split at locus l strictly conflicts with (fg_o, bg_o)
                for a, b, bl in sp_l:
                    if _splits_incompatible(fg_o, bg_o, a, b):
                        conflict_mat[c_idx, l_idx] = True
                        est_muts = bl * eff_L
                        roef_mat[c_idx, l_idx] = float(_roef_bounded_channel(-1.5 * est_muts, eps=0.1))
                        break

    # Filter to replicated evolutionary factors meeting min_support_loci & min_gcf
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, K, size=(bootstrap_replicates, K)) if K > 0 else np.empty((0, 0), int)

    kept_records = []
    for c_idx, (fg, bg) in enumerate(raw_candidates):
        n_elig = int(eligible_mat[c_idx].sum())
        n_supp = int(support_mat[c_idx].sum())
        n_conf = int(conflict_mat[c_idx].sum())
        if n_elig < 1 or n_supp < min_support_loci:
            continue
        gcf = n_supp / float(n_elig)
        res_denom = max(1, n_supp + n_conf)
        res_gcf = n_supp / float(res_denom)
        if gcf < min_gcf and res_gcf < max(min_gcf, 0.10):
            continue

        # Locus bootstrap reproducibility: fraction of resamples where factor reaches min_support_loci & gcf >= 0.5 * min_gcf
        if bootstrap_replicates > 0:
            b_supp = support_mat[c_idx][boot_indices].sum(axis=1)
            b_elig = np.maximum(1, eligible_mat[c_idx][boot_indices].sum(axis=1))
            b_rate = float(((b_supp >= max(2, min_support_loci // 2)) & ((b_supp / b_elig) >= 0.5 * min_gcf)).mean())
        else:
            b_rate = 1.0

        kept_records.append(dict(
            fg=fg,
            bg=bg,
            c_idx=c_idx,
            eligible_loci=n_elig,
            support_loci=n_supp,
            conflict_loci=n_conf,
            unresolved_loci=n_elig - n_supp - n_conf,
            gcf=gcf,
            resolved_gcf=res_gcf,
            roef_score=float(roef_mat[c_idx].sum()),
            bootstrap_support=b_rate,
        ))

    # Sort descending by support_loci, then roef_score
    kept_records.sort(key=lambda r: (-r['support_loci'], -r['roef_score'], sorted(r['fg'])))

    # 3. Greedily identify Maximum-Concordance Compatible Primary Backbone vs Overlapping Secondary Factors
    backbone_indices: list[int] = []
    for idx_r, rec in enumerate(kept_records):
        if all(
            not _splits_incompatible(rec['fg'], rec['bg'], kept_records[b_i]['fg'], kept_records[b_i]['bg'])
            for b_i in backbone_indices
        ):
            backbone_indices.append(idx_r)
    backbone_set = set(backbone_indices)

    factor_ids = [f'ML-F{k + 1:02d}' for k in range(len(kept_records))]
    factors: list[MultiLocusFactor] = []
    for idx_r, rec in enumerate(kept_records):
        overlaps = [
            factor_ids[j]
            for j, other in enumerate(kept_records)
            if j != idx_r and _splits_incompatible(rec['fg'], rec['bg'], other['fg'], other['bg'])
        ]
        fg_sorted = sorted(rec['fg'])
        bg_sorted = sorted(rec['bg'])
        factors.append(MultiLocusFactor(
            id=factor_ids[idx_r],
            foreground_pops=[unique_pops[i] for i in fg_sorted],
            background_pops=[unique_pops[i] for i in bg_sorted],
            foreground_indices=fg_sorted,
            eligible_loci=rec['eligible_loci'],
            support_loci=rec['support_loci'],
            conflict_loci=rec['conflict_loci'],
            unresolved_loci=rec['unresolved_loci'],
            gcf=round(rec['gcf'], 4),
            resolved_gcf=round(rec['resolved_gcf'], 4),
            roef_score=round(rec['roef_score'], 3),
            bootstrap_support=round(rec['bootstrap_support'], 4),
            in_primary_backbone=(idx_r in backbone_set),
            overlapping_factors=overlaps,
        ))

    # 4. Exact MSC Quartet-Symmetry Test on Overlapping Factor Collisions (ILS vs Reticulation)
    # Precompute population-pair average observability across K loci to pick best-covered anchor per Venn quadrant
    obs_freq = np.zeros(P, dtype=int)
    for obs in locus_observed:
        for p_i in obs:
            obs_freq[p_i] += 1

    def _pick_anchor(quad: frozenset[int], prefer_outgroup: bool = False) -> int:
        if prefer_outgroup and outgroup_idx is not None and outgroup_idx in quad:
            return outgroup_idx
        return max(sorted(quad), key=lambda p_i: (obs_freq[p_i], -p_i))

    tested_quartets: dict[tuple[int, int, int, int], dict] = {}
    for sec_i, sec_rec in enumerate(kept_records):
        if sec_i in backbone_set:
            continue
        for pri_i in backbone_indices:
            pri_rec = kept_records[pri_i]
            if not _splits_incompatible(pri_rec['fg'], pri_rec['bg'], sec_rec['fg'], sec_rec['bg']):
                continue
            # Four non-empty Venn quadrants
            q11 = pri_rec['fg'] & sec_rec['fg']   # Shared focal / putative admixed lineage(s)
            q10 = pri_rec['fg'] & sec_rec['bg']   # Primary partner clade 1
            q01 = pri_rec['bg'] & sec_rec['fg']   # Secondary overlapping partner clade 2
            q00 = pri_rec['bg'] & sec_rec['bg']   # External reference / outgroup quadrant

            # Choose one fixed single-population anchor per quadrant to guarantee exact MSC 50:50 null symmetry
            a11 = _pick_anchor(q11)
            a10 = _pick_anchor(q10)
            a01 = _pick_anchor(q01)
            a00 = _pick_anchor(q00, prefer_outgroup=True)
            q_key = tuple(sorted((a11, a10, a01, a00)))
            if q_key in tested_quartets:
                tested_quartets[q_key]['factor_pairs'].append((factor_ids[pri_i], factor_ids[sec_i]))
                continue

            # Count resolved 4-taxon quartet topologies directly via Buneman's 4-point condition
            # on (a11, a10, a01, a00) so intermediate side-branches in large N-taxon trees never fragment paths:
            # T1: (a11, a10) | (a01, a00)  [Primary backbone resolution]
            # T2: (a11, a01) | (a10, a00)  [Secondary overlapping factor resolution]
            # T3: (a11, a00) | (a10, a01)  [Complementary third discordant resolution]
            n1 = n2 = n3 = 0
            q_set = frozenset((a11, a10, a01, a00))
            for l_idx in range(K):
                fd = locus_full_dists[l_idx]
                if fd is None or not q_set.issubset(locus_observed[l_idx]):
                    continue
                s1 = fd[a11, a10] + fd[a01, a00]
                s2 = fd[a11, a01] + fd[a10, a00]
                s3 = fd[a11, a00] + fd[a10, a01]
                if not np.isfinite(s1 + s2 + s3):
                    continue
                s_min = min(s1, s2, s3)
                s_mid = (s1 + s2 + s3) - s_min - max(s1, s2, s3)
                min_b = 0.5 / max(locus_eff_lengths[l_idx], 20.0)
                if 0.5 * (s_mid - s_min) <= min_b:
                    continue
                if s1 == s_min:
                    n1 += 1
                elif s2 == s_min:
                    n2 += 1
                else:
                    n3 += 1

            # Sort the three quartet counts so major topology is c_major, and two minor topologies are c_minor1 >= c_minor2
            topo_entries = [
                ('primary', n1, (q11, q10, q01, q00), (a11, a10, a01, a00)),
                ('secondary', n2, (q11, q01, q10, q00), (a11, a01, a10, a00)),
                ('complementary', n3, (q11, q00, q10, q01), (a11, a00, a10, a01)),
            ]
            topo_entries.sort(key=lambda t: -t[1])
            major_cnt = topo_entries[0][1]
            minor_hi = topo_entries[1][1]
            minor_lo = topo_entries[2][1]
            m_disc = minor_hi + minor_lo
            raw_p = float(binomtest(minor_hi, m_disc, p=0.5, alternative='two-sided').pvalue) if m_disc >= 4 else 1.0
            total_res = max(1, major_cnt + m_disc)
            excess_gamma = max(0.0, (minor_hi - minor_lo) / float(total_res))

            # Identify focal bridge & two parental clades from the major vs excess-minor resolutions
            # Major splits (X, Y) | (Z, W) and Excess-Minor splits (X, Z) | (Y, W) -> X (or Z) bridges Y and Z!
            _, _, maj_q, maj_a = topo_entries[0]
            _, _, min_q, min_a = topo_entries[1]
            # Find the non-outgroup quadrant that switches partner between major and excess-minor
            # In major: (maj_q[0] U maj_q[1]) | (maj_q[2] U maj_q[3])
            # If outgroup_idx is in maj_q[3] (e.g. q00), then maj_q[0] switches from maj_q[1] to maj_q[2]!
            focal_q, parent1_q, parent2_q, ref_q = q11, q10, q01, q00
            if outgroup_idx is not None:
                # Place quadrant containing outgroup as ref_q
                quads_4 = [q11, q10, q01, q00]
                maj_side_no_out = (maj_q[0], maj_q[1]) if outgroup_idx not in (maj_q[0] | maj_q[1]) else (maj_q[2], maj_q[3])
                maj_side_with_out = (maj_q[2], maj_q[3]) if outgroup_idx not in (maj_q[0] | maj_q[1]) else (maj_q[0], maj_q[1])
                donor_q = maj_side_with_out[0] if outgroup_idx not in maj_side_with_out[0] else maj_side_with_out[1]
                ref_o = maj_side_with_out[1] if donor_q == maj_side_with_out[0] else maj_side_with_out[0]
                # Between maj_side_no_out[0] and [1], whichever pairs with donor_q in minor_hi is the focal introgressant!
                min_pair_no_out = (min_q[0] | min_q[1]) if outgroup_idx not in (min_q[0] | min_q[1]) else (min_q[2] | min_q[3])
                if maj_side_no_out[0].issubset(min_pair_no_out) and donor_q.issubset(min_pair_no_out):
                    focal_q, parent1_q, parent2_q, ref_q = maj_side_no_out[0], maj_side_no_out[1], donor_q, ref_o
                elif maj_side_no_out[1].issubset(min_pair_no_out) and donor_q.issubset(min_pair_no_out):
                    focal_q, parent1_q, parent2_q, ref_q = maj_side_no_out[1], maj_side_no_out[0], donor_q, ref_o

            tested_quartets[q_key] = dict(
                anchor_quartet=[unique_pops[a11], unique_pops[a10], unique_pops[a01], unique_pops[a00]],
                focal_lineage=[unique_pops[i] for i in sorted(focal_q)],
                parent_group_1=[unique_pops[i] for i in sorted(parent1_q)],
                parent_group_2=[unique_pops[i] for i in sorted(parent2_q)],
                reference_group=[unique_pops[i] for i in sorted(ref_q)],
                counts=dict(major=int(major_cnt), minor_excess=int(minor_hi), minor_control=int(minor_lo)),
                resolved_loci=int(major_cnt + m_disc),
                excess_reticulate_share=round(excess_gamma, 4),
                raw_p=raw_p,
                factor_pairs=[(factor_ids[pri_i], factor_ids[sec_i])],
            )

    # Apply Holm-Bonferroni FWER correction across all tested overlapping quartets
    quartet_tests = sorted(tested_quartets.values(), key=lambda r: r['raw_p'])
    m_tests = len(quartet_tests)
    running_max = 0.0
    for rank, qt in enumerate(quartet_tests):
        adj = min(1.0, qt['raw_p'] * (m_tests - rank))
        running_max = max(running_max, adj)
        qt['holm_p'] = running_max
        qt['mechanism'] = (
            'reticulate_introgression_or_hybridization'
            if running_max <= alpha_fwer and qt['counts']['minor_excess'] >= max(3, min_support_loci)
            else 'incomplete_lineage_sorting_or_symmetric_conflict'
        )

    reticulate_hotspots = [
        qt for qt in quartet_tests if qt['mechanism'] == 'reticulate_introgression_or_hybridization'
    ]

    return dict(
        loci_count=K,
        population_count=P,
        populations=unique_pops,
        outgroup=unique_pops[outgroup_idx] if outgroup_idx is not None else None,
        taxonomy_input=False,
        primary_backbone_factor_count=sum(1 for f in factors if f.in_primary_backbone),
        secondary_overlapping_factor_count=sum(1 for f in factors if not f.in_primary_backbone),
        reticulate_hotspot_count=len(reticulate_hotspots),
        factors=[
            dict(
                id=f.id,
                foreground_pops=f.foreground_pops,
                background_pops=f.background_pops,
                eligible_loci=f.eligible_loci,
                support_loci=f.support_loci,
                conflict_loci=f.conflict_loci,
                unresolved_loci=f.unresolved_loci,
                gcf=f.gcf,
                resolved_gcf=f.resolved_gcf,
                roef_score=f.roef_score,
                bootstrap_support=f.bootstrap_support,
                in_primary_backbone=f.in_primary_backbone,
                overlapping_factors=f.overlapping_factors,
            )
            for f in factors
        ],
        overlap_symmetry_tests=quartet_tests,
        reticulate_hotspots=reticulate_hotspots,
    )
