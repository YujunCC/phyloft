"""Post-fit patchwork database auditor and fault-tolerant open-set barcoding.

1. `audit_patchwork_database`: Strictly post-fit audit (`taxonomy_input=False`
   during fitting) comparing multi-signal ROEF connections and overlapping units
   against curatorial taxon names to surface:
   - Cytonuclear / cross-source discordance vouchers;
   - Heterozygous IUPAC ribotype bridging specimens;
   - Putative misidentified / out-of-place historical vouchers;
   - Polyphyletic species names spanning mutually excluded repeatable units.
2. `design_diagnostic_barcode` & `classify_openset_barcode`: Fault-tolerant
   multi-marker feature selection and 3-state open-set specimen classification
   (`assigned`, `admixed_or_transitional`, `unresolved`).
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
from .roef_multisignal import (
    EncodedSource,
    MultiSignalUnit,
    multisignal_signature_bounds,
    _ALLOWED4,
    _ALLOWED2,
    _CARD4,
    _INFORMATIVE4,
    _WEIGHTS4,
    _WEIGHTS2,
)


def _binomial_species(reviewed_name: str) -> str:
    """Extract 'Genus species' binomial from a reviewed botanical taxon string."""
    tokens = str(reviewed_name or '').strip().split()
    if len(tokens) >= 2 and tokens[0][0].isupper() and tokens[1][0].islower():
        return f'{tokens[0]} {tokens[1]}'
    return str(reviewed_name or '').strip()


def audit_patchwork_database(
    atlas: dict,
    metadata: list[dict] | None = None,
    *,
    min_enrichment: float = 3.0,
) -> dict:
    """Audit a fitted ROEF atlas against post-fit taxonomic annotations."""
    if atlas.get('taxonomy_input', False):
        raise ValueError('Audit requires an atlas fitted with taxonomy_input=False')
    ids = atlas['ids']
    n = len(ids)
    meta = metadata if metadata is not None else atlas.get('metadata', [{} for _ in range(n)])
    if len(meta) != n:
        raise ValueError('metadata length must match atlas ids')

    species_of = [_binomial_species(m.get('reviewed_name', ids[i])) for i, m in enumerate(meta)]
    full_name_of = [str(m.get('reviewed_name', ids[i])) for i, m in enumerate(meta)]
    voucher_of = [str(m.get('voucher', '') or ids[i]) for i, m in enumerate(meta)]
    pops = atlas.get('populations', ids)

    # Map active vouchers per species per source
    sources = atlas.get('sources', {})
    source_names = [s for s, info in sources.items() if info.get('status') == 'fitted']

    active_by_src: dict[str, set[int]] = {}
    out_edges_by_src: dict[str, dict[int, list[dict]]] = {}
    units_by_src: dict[str, list[dict]] = {}

    for s in source_names:
        s_info = sources[s]
        active_by_src[s] = set(map(int, s_info.get('active', [])))
        adj: dict[int, list[dict]] = defaultdict(list)
        for e in s_info.get('edges', []):
            adj[int(e['a'])].append(e)
        out_edges_by_src[s] = adj
        units_by_src[s] = s_info.get('units', [])

    # Count distinct provenance identities per species
    sp_vouchers: dict[str, set[str]] = defaultdict(set)
    for i, sp in enumerate(species_of):
        if sp:
            sp_vouchers[sp].add(str(pops[i]))

    # 1. Cytonuclear / cross-source discordance
    cytonuclear_discordance = []
    if len(source_names) >= 2:
        for i in range(n):
            sp_i = species_of[i]
            src_profiles = {}
            for s in source_names:
                if i not in active_by_src[s]:
                    continue
                rep_edges = [
                    e for e in out_edges_by_src[s].get(i, [])
                    if e.get('status') == 'repeatable' and e.get('relative_enrichment', 0.0) >= min_enrichment
                ]
                if not rep_edges:
                    continue
                nbr_species = Counter(species_of[int(e['b'])] for e in rep_edges)
                conspecific_active = sum(
                    1 for j in active_by_src[s] if species_of[j] == sp_i and str(pops[j]) != str(pops[i])
                )
                top_sp, top_cnt = nbr_species.most_common(1)[0]
                src_profiles[s] = dict(
                    total_repeatable=len(rep_edges),
                    has_conspecific=(sp_i in nbr_species),
                    conspecific_available=conspecific_active,
                    dominant_neighbor_species=top_sp,
                    dominant_fraction=top_cnt / float(len(rep_edges)),
                )
            if len(src_profiles) >= 2:
                dom_set = {p['dominant_neighbor_species'] for p in src_profiles.values()}
                has_own = any(p['has_conspecific'] for p in src_profiles.values())
                has_alien_only = any(
                    (not p['has_conspecific']) and p['conspecific_available'] >= 1 and p['dominant_fraction'] >= 0.75
                    for p in src_profiles.values()
                )
                if (has_own and has_alien_only) or (len(dom_set) >= 2 and all(p['dominant_fraction'] >= 0.75 for p in src_profiles.values())):
                    cytonuclear_discordance.append(dict(
                        material=i,
                        id=ids[i],
                        reviewed_name=full_name_of[i],
                        species=sp_i,
                        voucher=voucher_of[i],
                        source_profiles=src_profiles,
                    ))

    # 2. Heterozygous IUPAC ribotype bridges
    heterozygous_bridges = []
    for s in source_names:
        s_info = sources[s]
        bridging_map: dict[int, list[str]] = defaultdict(list)
        for u in s_info.get('units', []):
            for m_i in u.get('bridging_heterozygotes', []):
                bridging_map[int(m_i)].append(u['id'])
        iupac_by_mat: dict[int, list[dict]] = defaultdict(list)
        for rec in s_info.get('iupac_records', []):
            iupac_by_mat[int(rec['material'])].append(rec)
        for m_i in sorted(set(bridging_map) | {k for k, v in iupac_by_mat.items() if len(v) >= 2}):
            heterozygous_bridges.append(dict(
                material=m_i,
                id=ids[m_i],
                source=s,
                reviewed_name=full_name_of[m_i],
                voucher=voucher_of[m_i],
                bridged_units=bridging_map.get(m_i, []),
                polymorphic_iupac_sites=[
                    f"{r['marker']}:{r['marker_column_1based']}({r['iupac']}={'/'.join(r['alleles'])})"
                    for r in iupac_by_mat.get(m_i, [])
                ],
            ))

    # 3. Alien-embedded vouchers, strictly separated into:
    #    (a) `putative_voucher_misidentifications`: >= 2 independent sources concordantly
    #        embed the voucher into the same alien species with zero conspecific links;
    #    (b) `single_source_alien_embeddings`: only 1 source embeds the voucher into an
    #        alien species (could reflect genuine organelle capture / introgression or an
    #        unverified single-marker voucher awaiting nuclear confirmation).
    putative_misidentifications = []
    single_source_alien_embeddings = []
    for i in range(n):
        sp_i = species_of[i]
        if len(sp_vouchers.get(sp_i, ())) < 3:
            continue
        evaluated_sources = []
        alien_by_source: dict[str, Counter] = {}
        alien_targets = Counter()
        any_conspecific_link = False
        for s in source_names:
            if i not in active_by_src[s]:
                continue
            conspecific_others = [
                j for j in active_by_src[s] if species_of[j] == sp_i and str(pops[j]) != str(pops[i])
            ]
            if len(conspecific_others) < 2:
                continue
            all_edges_i = out_edges_by_src[s].get(i, [])
            if any(species_of[int(e['b'])] == sp_i for e in all_edges_i):
                any_conspecific_link = True
                break
            rep_edges = [
                e for e in all_edges_i
                if e.get('status') == 'repeatable' and e.get('relative_enrichment', 0.0) >= min_enrichment
            ]
            # Evaluate species-level alien embedding on specimen-level repeatable edges plus
            # taxonomically pure repeatable units (>=75% of other members from a single alien
            # species and zero conspecifics). Coarse multi-species clade units are ignored so
            # broad clade pools cannot dilute species-level counts or create false conspecific hits.
            unit_aliens = Counter()
            for u in units_by_src[s]:
                if u.get('status') != 'repeatable':
                    continue
                umem = [int(m_idx) for m_idx in u.get('members', [])]
                if i not in umem:
                    continue
                others = [m_idx for m_idx in umem if m_idx != i and str(pops[m_idx]) != str(pops[i])]
                if not others or any(species_of[m_idx] == sp_i for m_idx in others):
                    continue
                o_cnt = Counter(species_of[m_idx] for m_idx in others)
                top_o_sp, top_o_n = o_cnt.most_common(1)[0]
                if top_o_sp != sp_i and (top_o_n / float(len(others))) >= 0.75:
                    unit_aliens[top_o_sp] += top_o_n
            if rep_edges or unit_aliens:
                evaluated_sources.append(s)
                src_cnt = Counter(species_of[int(e['b'])] for e in rep_edges)
                for sp_a, cnt_a in unit_aliens.items():
                    src_cnt[sp_a] += cnt_a
                alien_by_source[s] = src_cnt
                alien_targets.update(src_cnt)
        if not any_conspecific_link and evaluated_sources and alien_targets:
            best_alien, best_cnt = alien_targets.most_common(1)[0]
            total_rep = sum(alien_targets.values())
            if best_alien != sp_i and (best_cnt / float(total_rep)) >= 0.75:
                concordant_sources = [
                    s for s in evaluated_sources
                    if alien_by_source[s].most_common(1)[0][0] == best_alien
                ]
                rec = dict(
                    material=i,
                    id=ids[i],
                    reviewed_name=full_name_of[i],
                    voucher=voucher_of[i],
                    annotated_species=sp_i,
                    embedded_in_species=best_alien,
                    supporting_sources=concordant_sources,
                    repeatable_alien_links=int(best_cnt),
                    total_repeatable_links=int(total_rep),
                )
                if len(concordant_sources) >= 2:
                    putative_misidentifications.append(rec)
                else:
                    rec['interpretation'] = 'organelle_capture_or_unverified_single_marker_voucher'
                    single_source_alien_embeddings.append(rec)

    # 4. Polyphyletic species names spanning mutually disjoint repeatable units
    polyphyletic_splits = []
    for s in source_names:
        rep_units = [u for u in units_by_src[s] if u.get('status') == 'repeatable']
        sp_to_units: dict[str, list[tuple[str, set[int]]]] = defaultdict(list)
        for u in rep_units:
            mset = set(map(int, u['members']))
            by_sp: dict[str, set[int]] = defaultdict(set)
            for m_i in mset:
                by_sp[species_of[m_i]].add(m_i)
            for sp, sp_mats in by_sp.items():
                if len({str(pops[m_i]) for m_i in sp_mats}) >= 1:
                    sp_to_units[sp].append((u['id'], mset))
        for sp, ulist in sorted(sp_to_units.items()):
            if len(ulist) < 2:
                continue
            # Check if at least two repeatable units containing `sp` are completely disjoint in overall membership
            disjoint_pairs = []
            for a_idx in range(len(ulist)):
                for b_idx in range(a_idx + 1, len(ulist)):
                    uid1, m1 = ulist[a_idx]
                    uid2, m2 = ulist[b_idx]
                    if m1.isdisjoint(m2):
                        v1 = [voucher_of[i] for i in sorted(m1) if species_of[i] == sp]
                        v2 = [voucher_of[i] for i in sorted(m2) if species_of[i] == sp]
                        if set(v1) != set(v2):
                            disjoint_pairs.append(dict(unit_a=uid1, vouchers_a=v1, unit_b=uid2, vouchers_b=v2))
            if disjoint_pairs:
                polyphyletic_splits.append(dict(
                    species=sp,
                    source=s,
                    disjoint_unit_splits=disjoint_pairs[:4],
                ))

    return dict(
        material_count=n,
        evaluated_sources=source_names,
        taxonomy_used_in_fit=False,
        summary_counts=dict(
            cytonuclear_discordance=len(cytonuclear_discordance),
            heterozygous_ribotype_bridges=len(heterozygous_bridges),
            putative_voucher_misidentifications=len(putative_misidentifications),
            single_source_alien_embeddings=len(single_source_alien_embeddings),
            polyphyletic_species_splits=len(polyphyletic_splits),
        ),
        cytonuclear_discordance=cytonuclear_discordance,
        heterozygous_ribotype_bridges=heterozygous_bridges,
        putative_voucher_misidentifications=putative_misidentifications,
        single_source_alien_embeddings=single_source_alien_embeddings,
        polyphyletic_species_splits=polyphyletic_splits,
    )


@dataclass
class BarcodePanel:
    unit_ids: list[str]
    restricted_units: list[MultiSignalUnit]
    unit_member_sets: list[set[int]]
    selected_features: list[tuple[str, int, str]]  # (kind, index, label)


def design_diagnostic_barcode(
    units: list[MultiSignalUnit],
    *,
    unit_ids: list[str] | None = None,
    min_redundancy: int = 3,
    max_features: int = 32,
) -> BarcodePanel:
    """Select a compact, marker-diversified fault-tolerant diagnostic feature panel."""
    if not units:
        return BarcodePanel([], [], [], [])
    uids = [f'U{k + 1:02d}' for k in range(len(units))] if unit_ids is None else list(unit_ids)

    # Collect candidate features across all units
    feat_to_units: dict[tuple[str, int], list[tuple[int, float, str, str]]] = defaultdict(list)
    for u_i, u in enumerate(units):
        for fk, fi, fl, gn in zip(u.feature_kinds, u.feature_indices.tolist(), u.feature_labels, u.gains.tolist()):
            marker = fl.split(':')[0] if ':' in fl else fk
            feat_to_units[(fk, int(fi))].append((u_i, float(gn), fl, marker))

    selected: list[tuple[str, int, str]] = []
    selected_set: set[tuple[str, int]] = set()
    unit_cover = np.zeros(len(units), dtype=int)
    unit_markers: list[set[str]] = [set() for _ in range(len(units))]

    while len(selected) < min(max_features, len(feat_to_units)):
        best_key = None
        best_val = -1.0
        under_covered = unit_cover < min_redundancy
        for f_key, hits in feat_to_units.items():
            if f_key in selected_set:
                continue
            val = 0.0
            for u_i, gn, _, marker in hits:
                if under_covered[u_i]:
                    # Strong priority for uncovered units and marker diversity (missing-amplicon fault tolerance)
                    diversity_bonus = 1.6 if marker not in unit_markers[u_i] else 1.0
                    val += 10.0 * diversity_bonus * max(gn, 0.1)
                else:
                    val += 0.25 * max(gn, 0.05)
            if val > best_val:
                best_val = val
                best_key = f_key
        if best_key is None or best_val <= 0:
            break
        selected_set.add(best_key)
        first_label = feat_to_units[best_key][0][2]
        selected.append((best_key[0], best_key[1], first_label))
        for u_i, _, _, marker in feat_to_units[best_key]:
            unit_cover[u_i] += 1
            unit_markers[u_i].add(marker)

    # Restrict each unit's diagnostic profile strictly to the selected barcode panel
    restricted: list[MultiSignalUnit] = []
    member_sets: list[set[int]] = []
    for u in units:
        keep_pos = [
            pos for pos, (fk, fi) in enumerate(zip(u.feature_kinds, u.feature_indices.tolist()))
            if (fk, int(fi)) in selected_set
        ]
        if not keep_pos:
            keep_pos = [0]
        restricted.append(MultiSignalUnit(
            members=u.members,
            known=u.known,
            feature_kinds=[u.feature_kinds[p] for p in keep_pos],
            feature_indices=u.feature_indices[keep_pos],
            feature_labels=[u.feature_labels[p] for p in keep_pos],
            gains=u.gains[keep_pos],
            foreground=[u.foreground[p] for p in keep_pos],
            background=[u.background[p] for p in keep_pos],
            score=float(u.gains[keep_pos].sum()),
        ))
        member_sets.append(set(map(int, np.flatnonzero(u.members).tolist())))

    return BarcodePanel(uids, restricted, member_sets, selected)


def classify_openset_barcode(
    panel: BarcodePanel,
    query_encoded: EncodedSource,
    *,
    reference_encoded: EncodedSource | None = None,
    positive_threshold: float = float(np.log(4.0)),
    max_contradiction: float | None = float(np.log(9.0)),
    min_bridging_sites: int = 2,
) -> list[dict]:
    """3-state open-set specimen assignment using the fault-tolerant diagnostic panel.

    States:
    - `assigned`: matches one unit (or nested sub-clade hierarchy) above `positive_threshold`
      without accumulating strong internal diagnostic contradiction (`neg_sum > -max_contradiction`,
      guarding against outgroup symplesiomorphy on unrooted bipartitions).
    - `admixed_or_transitional`: positively matches >=2 mutually disjoint units (mosaic
      recombinant), exhibits >= `min_bridging_sites` heterozygous 2-allele IUPAC calls bridging
      foreground and background diagnostic states, or (when `reference_encoded` is supplied)
      carries >= `min_bridging_sites` 2-allele IUPAC calls on polymorphic reference SNP columns
      whose alleles are observed in the reference library.
    - `unresolved`: insufficient observed diagnostic sites or out-of-distribution lineage
      excluded or contradiction-rejected by all panel units.
    """
    nq = query_encoded.n_materials
    if not panel.restricted_units:
        return [dict(query=i, status='unresolved', matched_units=[], bridging_units=[]) for i in range(nq)]

    bounds_per_unit = [
        multisignal_signature_bounds(u, query_encoded, threshold=positive_threshold, min_calls=2)
        for u in panel.restricted_units
    ]

    # Per-unit negative contradiction sum to guard against outgroup symplesiomorphy
    neg_sum_per_unit: list[np.ndarray] = []
    for u in panel.restricted_units:
        neg_s = np.zeros(nq, dtype=np.float64)
        for fk, fi, fg, bg in zip(u.feature_kinds, u.feature_indices.tolist(), u.foreground, u.background):
            llr = np.log(np.maximum(fg, 1e-300) / np.maximum(bg, 1e-300))
            if fk == 'snp':
                m = query_encoded.snp_masks[:, fi]
                called = _INFORMATIVE4[m]
                sc = np.where(called, _WEIGHTS4[m] @ llr, 0.0)
            else:
                ic = query_encoded.indel_states[:, fi] if fi < query_encoded.n_indel_features else np.full(nq, 2, dtype=np.uint8)
                called = ic < 2
                sc = np.where(called, _WEIGHTS2[ic] @ llr, 0.0)
            neg_s += np.minimum(0.0, sc)
        neg_sum_per_unit.append(neg_s)

    # Optional reference-polymorphic IUPAC heterozygote verification (prevents SIC indels
    # in a compact diagnostic panel from masking polymorphic heterozygous SNP peaks)
    ref_poly_iupac_hits = np.zeros(nq, dtype=int)
    if reference_encoded is not None and reference_encoded.n_snp_columns == query_encoded.n_snp_columns:
        ref_masks = reference_encoded.snp_masks
        col_obs_bits = np.zeros(ref_masks.shape[1], dtype=np.uint8)
        for b in range(4):
            bit = np.uint8(1 << b)
            col_obs_bits |= np.where((ref_masks == bit).any(axis=0), bit, np.uint8(0))
        poly_cols = _CARD4[col_obs_bits] >= 2
        q_masks = query_encoded.snp_masks
        ref_poly_iupac_hits = (
            (_CARD4[q_masks] == 2) & poly_cols[None, :] & ((q_masks & col_obs_bits[None, :]) == q_masks)
        ).sum(axis=1)

    decisions = []
    for qi in range(nq):
        pos_units: list[int] = []
        bridge_units: list[int] = []
        unit_scores: dict[str, float] = {}
        max_calls = 0

        for ui, (uid, b) in enumerate(zip(panel.unit_ids, bounds_per_unit)):
            c_i = int(b['calls'][qi])
            max_calls = max(max_calls, c_i)
            eff_min = min(2, len(panel.restricted_units[ui].feature_kinds))
            if c_i >= eff_min:
                s_i = float(b['score'][qi])
                neg_i = float(neg_sum_per_unit[ui][qi])
                unit_scores[uid] = round(s_i, 4)
                if s_i >= positive_threshold and (max_contradiction is None or neg_i > -max_contradiction):
                    pos_units.append(ui)
                if int(b['bridging_sites'][qi]) >= min_bridging_sites and float(b['upper'][qi]) >= positive_threshold:
                    bridge_units.append(ui)

        # Check whether matched positive units are mutually disjoint (non-nested)
        has_disjoint_matches = False
        for idx1 in range(len(pos_units)):
            for idx2 in range(idx1 + 1, len(pos_units)):
                m1 = panel.unit_member_sets[pos_units[idx1]]
                m2 = panel.unit_member_sets[pos_units[idx2]]
                jacc = len(m1 & m2) / float(max(1, len(m1 | m2)))
                sub_ratio = len(m1 & m2) / float(max(1, min(len(m1), len(m2))))
                if jacc < 0.20 and sub_ratio < 0.50:
                    has_disjoint_matches = True
                    break

        ref_het_count = int(ref_poly_iupac_hits[qi])
        if has_disjoint_matches or len(bridge_units) > 0 or ref_het_count >= min_bridging_sites:
            status = 'admixed_or_transitional'
        elif len(pos_units) >= 1:
            status = 'assigned'
        else:
            status = 'unresolved'

        best_uid = None
        if pos_units:
            best_ui = max(pos_units, key=lambda ui: float(bounds_per_unit[ui]['score'][qi]))
            best_uid = panel.unit_ids[best_ui]

        decisions.append(dict(
            query=qi,
            status=status,
            primary_unit=best_uid,
            matched_units=[panel.unit_ids[ui] for ui in pos_units],
            bridging_units=[panel.unit_ids[ui] for ui in bridge_units],
            reference_polymorphic_iupac_sites=ref_het_count,
            max_observed_diagnostic_sites=max_calls,
            unit_scores=unit_scores,
        ))
    return decisions
