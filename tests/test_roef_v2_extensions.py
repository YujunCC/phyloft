import json
import subprocess
import sys
import numpy as np
from radiation_phylo.roef_connections import fit_connections
from radiation_phylo.roef_multisignal import (
    encode_multisignal_alignment,
    dna_codes_to_encoded_source,
    fit_multisignal_connections,
    discover_multisignal_units,
    multisignal_signature_bounds,
    build_multisignal_atlas,
)
from radiation_phylo.roef_multilocus import discover_multilocus_roef
from radiation_phylo.roef_audit import (
    audit_patchwork_database,
    design_diagnostic_barcode,
    classify_openset_barcode,
)


def test_multisignal_reduces_identically_to_v1_on_standard_acgt_missing():
    rng = np.random.default_rng(20261220)
    x = rng.integers(0, 4, (16, 60), dtype=np.uint8)
    x[rng.random(x.shape) < 0.15] = 4
    pops = np.array([f'P{i // 2}' for i in range(16)])

    v1 = fit_connections(x, populations=pops, error=0.8)
    v2 = fit_multisignal_connections(dna_codes_to_encoded_source(x), populations=pops, error=0.8)

    r1 = v1.query(x, budget=None, exclude_populations=pops)
    r2 = v2.query(dna_codes_to_encoded_source(x), exclude_populations=pops)

    np.testing.assert_allclose(r1['weights'], r2['weights'], atol=1e-12)
    np.testing.assert_allclose(r1['log_evidence'], r2['log_evidence'], atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(r1['overlap'], r2['overlap'])


def test_sic_indel_distinguishes_internal_indels_from_terminal_unsequenced_and_nested_gaps():
    # Rows 0,1: wild-type spanning full 30bp
    # Rows 2,3: shared internal 4bp deletion at [12,16)
    # Row 4: strictly longer enclosing 8bp deletion at [10,18) -> SIC inapplicable (2) for [12,16)
    # Row 5: partial amplicon sequenced only on [18,30), padded with leading '----' -> missing (2) for [12,16)
    wt = 'ACGTACGTACGTGGGGACGTACGTACGTAA'
    d4 = 'ACGTACGTACGT----ACGTACGTACGTAA'
    d8 = 'ACGTACGTAC--------GTACGTACGTAA'
    part = '------------------GTACGTACGTAA'
    mat = np.array([list(s) for s in [wt, wt, d4, d4, d8, part]])
    # Fit strictly on rows 0..3 (simulating holdout where rows 4..5 are unseen test queries)
    enc = encode_multisignal_alignment(mat, fit_rows=np.array([0, 1, 2, 3]), min_marker_bases=10)
    assert enc.n_indel_features == 1
    col = enc.indel_states[:, 0].tolist()
    assert col == [0, 0, 1, 1, 2, 2]

    # Verify 1-bp homopolymer slippage is filtered out by default (min_indel_length=2)
    h0 = 'ACGTACGTACGTTTTTACGTACGTACGTAA'
    h1 = 'ACGTACGTACGTTTT-ACGTACGTACGTAA'
    hmat = np.array([list(s) for s in [h0, h0, h1, h1]])
    assert encode_multisignal_alignment(hmat).n_indel_features == 0
    assert encode_multisignal_alignment(hmat, min_indel_length=1).n_indel_features == 1


def test_iupac_heterozygotes_tighten_bounds_and_trigger_openset_admixed_detection():
    # Clade A (rows 0..3): C at 0..3, A elsewhere
    # Clade B (rows 4..7): T at 0..3, G at 4..7
    # Background Clade C (rows 8..11): T at 0..3, A at 4..7
    base = np.full((12, 30), 'A')
    base[0:4, 0:4] = 'C'
    base[4:12, 0:4] = 'T'
    base[4:8, 4:8] = 'G'
    enc_train = encode_multisignal_alignment(base)
    units = discover_multisignal_units(enc_train)
    assert len(units) >= 2

    panel = design_diagnostic_barcode(units, min_redundancy=3, max_features=12)
    # Construct 3 queries: (0) pure Clade A, (1) F1 hybrid (Y={C,T} at 0..3, R={A,G} at 4..7), (2) outgroup all-? / background
    q_pure = base[0].copy()
    q_hyb = base[8].copy()
    q_hyb[0:4] = 'Y'
    q_hyb[4:8] = 'R'
    q_nov = base[8].copy()
    enc_q = encode_multisignal_alignment(np.stack([q_pure, q_hyb, q_nov]), include_indels=False)

    # Check tightened IUPAC bounds compared to missing '?'
    q_miss = q_pure.copy()
    q_miss[0:4] = '?'
    b_hyb = multisignal_signature_bounds(units[0], enc_q)
    b_miss = multisignal_signature_bounds(units[0], encode_multisignal_alignment(q_miss[None], include_indels=False))
    assert b_hyb['bridging_sites'][1] >= 2
    assert (b_hyb['upper'][1] - b_hyb['lower'][1]) <= (b_miss['upper'][0] - b_miss['lower'][0]) + 1e-9

    preds = classify_openset_barcode(panel, enc_q)
    assert preds[0]['status'] == 'assigned'
    assert preds[1]['status'] == 'admixed_or_transitional'
    assert preds[2]['status'] == 'unresolved'


def test_multilocus_roef_separates_symmetric_ils_from_asymmetric_reticulation():
    rng = np.random.default_rng(42)
    ids = ['Out', 'A1', 'A2', 'H', 'B1', 'B2']

    def make_locus(clades: list[list[int]], muts: int = 4) -> np.ndarray:
        seq = rng.integers(0, 4, (1, 120), dtype=np.uint8)
        dna = np.tile(seq, (6, 1))
        col = 0
        for cl in clades:
            for _ in range(muts):
                dna[cl, col] = (dna[cl, col] + 1) % 4
                col += 1
        # Small terminal noise
        for i in range(6):
            c = 60 + i * 2
            dna[i, c] = (dna[i, c] + 1) % 4
        return dna

    # Dataset 1: Pure ILS (40 loci ((A1,A2),H) vs (B1,B2); 10 loci H+B; 10 loci A+B -> exact 10:10 minor symmetry!)
    pure_loci = (
        [make_locus([[1, 2], [1, 2, 3], [4, 5]]) for _ in range(40)]
        + [make_locus([[1, 2], [3, 4, 5], [4, 5]]) for _ in range(10)]
        + [make_locus([[1, 2], [1, 2, 4, 5], [4, 5]]) for _ in range(10)]
    )
    res_pure = discover_multilocus_roef(pure_loci, ids, outgroup='Out', min_support_loci=5)
    assert res_pure['reticulate_hotspot_count'] == 0

    # Dataset 2: Asymmetric introgression (38 loci ((A1,A2),H); 20 loci (H,(B1,B2)); only 2 loci (A,(B1,B2)))
    retic_loci = (
        [make_locus([[1, 2], [1, 2, 3], [4, 5]]) for _ in range(38)]
        + [make_locus([[1, 2], [3, 4, 5], [4, 5]]) for _ in range(20)]
        + [make_locus([[1, 2], [1, 2, 4, 5], [4, 5]]) for _ in range(2)]
    )
    res_retic = discover_multilocus_roef(retic_loci, ids, outgroup='Out', min_support_loci=5)
    assert res_retic['secondary_overlapping_factor_count'] >= 1
    assert res_retic['reticulate_hotspot_count'] >= 1
    hs = res_retic['reticulate_hotspots'][0]
    assert 'H' in hs['focal_lineage']
    assert hs['holm_p'] < 0.01


def test_audit_and_new_cli_subcommands(tmp_path):
    fa1 = tmp_path / 'cp.fa'
    fa2 = tmp_path / 'its.fa'
    # 11 samples across 3 species:
    # - s3 is annotated Genus alpha (s1,s2=seq_a) but carries Genus beta DNA in BOTH cp and ITS -> putative_voucher_misidentifications
    # - s10 is annotated Genus gamma (s7,s8,s9,s11=seq_c) with Genus beta cp DNA and NO ITS -> single_source_alien_embeddings
    seq_a = 'ACGTACGTACGT----ACGTACGTACGTAA'
    seq_b = 'TGCATGCATGCAATCGACGTACGTACGTCC'
    seq_c = 'GGGGCCCCAAAATTTTCCCCGGGGTTTTAA'
    miss = '?' * len(seq_a)
    cp_seqs = [seq_a, seq_a, seq_b, seq_b, seq_b, seq_b, seq_c, seq_c, seq_c, seq_b, seq_c]
    its_seqs = [seq_a, seq_a, seq_b, seq_b, seq_b, seq_b, seq_c, seq_c, seq_c, miss, seq_c]
    fa1.write_text(''.join(f'>s{i + 1}\n{sq}\n' for i, sq in enumerate(cp_seqs)))
    fa2.write_text(''.join(f'>s{i + 1}\n{sq}\n' for i, sq in enumerate(its_seqs)))
    meta_p = tmp_path / 'meta.json'
    meta_p.write_text(json.dumps({
        's1': {'reviewed_name': 'Genus alpha', 'voucher': 'V1'},
        's2': {'reviewed_name': 'Genus alpha', 'voucher': 'V2'},
        's3': {'reviewed_name': 'Genus alpha', 'voucher': 'V3_mislabelled'},
        's4': {'reviewed_name': 'Genus beta', 'voucher': 'V4'},
        's5': {'reviewed_name': 'Genus beta', 'voucher': 'V5'},
        's6': {'reviewed_name': 'Genus beta', 'voucher': 'V6'},
        's7': {'reviewed_name': 'Genus gamma', 'voucher': 'V7'},
        's8': {'reviewed_name': 'Genus gamma', 'voucher': 'V8'},
        's9': {'reviewed_name': 'Genus gamma', 'voucher': 'V9'},
        's10': {'reviewed_name': 'Genus gamma', 'voucher': 'V10_cp_capture_only'},
        's11': {'reviewed_name': 'Genus gamma', 'voucher': 'V11'},
    }))

    subprocess.run([
        sys.executable, '-m', 'radiation_phylo', 'roef',
        '--multisignal-fasta', f'cp={fa1}', '--multisignal-fasta', f'ITS={fa2}',
        '--metadata', str(meta_p), '--replicates', '48', '--minimum-bases', '10',
        '--out', str(tmp_path / 'ms_out'),
    ], check=True)
    subprocess.run([
        sys.executable, '-m', 'radiation_phylo', 'audit',
        '--atlas', str(tmp_path / 'ms_out/atlas.json'),
        '--out', str(tmp_path / 'audit_out'), '--min-enrichment', '2.0',
    ], check=True)
    aud = json.loads((tmp_path / 'audit_out/audit.json').read_text(encoding='utf8'))
    mis_ids = [r['id'] for r in aud['putative_voucher_misidentifications']]
    single_ids = [r['id'] for r in aud['single_source_alien_embeddings']]
    assert 's3' in mis_ids
    assert 's10' not in mis_ids
    assert 's10' in single_ids


def test_homopolymer_filter_terminal_padding_and_empirical_feature_counts():
    # 1. Poly-C homopolymer run (>=6bp CCCCCCCC) slippage indel is dropped while clean GGC 3bp indel is kept
    s_full = 'ACGTACGTCCCCCCCCACGTGGCACGTAAA'
    s_slip = 'ACGTACGTCCCCCC--ACGTGGCACGTAAA'
    s_del3 = 'ACGTACGTCCCCCCCCACGT---ACGTAAA'
    # Include an outgroup-induced all-gap column at index 0 and terminal '-' padding on row 5
    mat = np.array([list('-' + s) for s in [s_full, s_full, s_slip, s_del3, s_del3, '----------' + s_del3[10:]]])
    enc = encode_multisignal_alignment(mat, gap_radius=1, min_indel_length=2)
    # Only the clean GGC 3bp indel should survive; poly-C 2bp slippage is filtered; col 1 ('A') is not erased by col 0 all-gap '-'
    assert enc.n_indel_features == 1
    assert (enc.snp_masks[:5, 1] == 1).all()
    assert enc.snp_masks[5, 11] < 15  # first base after terminal '-' padding is preserved

    # 2. Sister clades A (rows 0..2: C at site 2..4) and B (rows 3..5: T at site 2..4, plus shared non-outgroup sites)
    # bridged by F1 heterozygote (row 6: Y={C,T} at site 2..4) do NOT collapse into one merged clade
    seqs = np.full((11, 24), 'A')
    seqs[0:7, 6:10] = 'G'   # shared macro-group (A + B + F1) vs background rows 7..10 ('A')
    seqs[0:3, 2:5] = 'C'    # Clade A unique SNPs
    seqs[3:6, 2:5] = 'T'    # Clade B
    seqs[6, 2:5] = 'Y'      # F1 bridge between Clade A ('C') and Clade B ('T')
    seqs[7:11, 2:5] = 'T'
    enc2 = encode_multisignal_alignment(seqs, include_indels=False)
    atlas = build_multisignal_atlas(
        {'ITS': enc2},
        [f'm{i}' for i in range(11)],
        replicates=16,
        minimum_bases=10,
    )
    its_units = atlas['sources']['ITS']['units']
    clade_a = [u for u in its_units if set(u['members']) == {0, 1, 2}]
    assert len(clade_a) == 1
    assert 6 in clade_a[0]['bridging_heterozygotes']
    f0 = clade_a[0]['features'][0]
    assert max(f0['empirical_foreground']) == 1.0
    assert f0['fg_total'] == 3
    assert len(clade_a[0]['member_stabilities']) == 3


def test_openset_anti_symplesiomorphy_guard_and_reference_polymorphic_iupac():
    # Two opposing ingroup clades (rows 0..3 vs rows 4..7):
    # - cols 0..3: derived in Clade B ('G'), ancestral ('A') in Clade A and outgroup
    # - cols 4..5: derived in Clade A ('C'), ancestral ('T') in Clade B and outgroup
    # - cols 10..11: polymorphic SNPs ('C' in Clade A, 'T' in Clade B) outside top-selected features
    base = np.full((8, 30), 'A')
    base[:, 4:6] = 'T'
    base[0:4, 4:6] = 'C'   # derived in Clade A
    base[4:8, 0:4] = 'G'   # derived in Clade B (4 sites -> outweighs 2 derived sites of Clade A on net sum!)
    base[0:4, 10:12] = 'C'
    base[4:8, 10:12] = 'T'
    enc_train = encode_multisignal_alignment(base, include_indels=False)
    units = discover_multisignal_units(enc_train, max_sites=6)
    panel = design_diagnostic_barcode(units, min_redundancy=6, max_features=6)

    # Queries:
    # (0) Pure Clade A
    # (1) Deep novel outgroup carrying ancestral 'A' at cols 0..3 (matching Clade A by symplesiomorphy)
    #     but contradicting Clade A's derived 'C' at cols 4..5 ('T')
    # (2) F1 hybrid carrying Y={C,T} at cols 10..11 (polymorphic reference columns)
    q_pure = base[0].copy()
    q_out = np.full(30, 'A')
    q_out[4:6] = 'T'
    q_out[10:12] = 'T'
    q_hyb = base[0].copy()
    q_hyb[10:12] = 'Y'
    enc_q = encode_multisignal_alignment(np.stack([q_pure, q_out, q_hyb]), include_indels=False)

    # Without contradiction guard, symplesiomorphic outgroup gets falsely assigned to Clade A
    preds_unguarded = classify_openset_barcode(panel, enc_q, max_contradiction=None)
    assert preds_unguarded[1]['status'] == 'assigned'

    # With canonical ln(9) guard + reference_encoded polymorphic IUPAC check:
    preds_guarded = classify_openset_barcode(panel, enc_q, reference_encoded=enc_train)
    assert preds_guarded[0]['status'] == 'assigned'
    assert preds_guarded[1]['status'] == 'unresolved'
    assert preds_guarded[2]['status'] == 'admixed_or_transitional'
    assert preds_guarded[2]['reference_polymorphic_iupac_sites'] >= 2


def test_audit_dual_source_misidentification_not_swamped_by_coarse_clade_units():
    # Two species (SpA: 0..3, SpB: 4..7) sharing a coarse clade unit (0..7) alongside a third species (SpC: 8..11).
    # Material 0 is truly SpA across BOTH nuc & org edges, but curatorial metadata mislabels it as SpB!
    # Even though material 0 shares a coarse multi-species unit with SpB, specimen-level repeatable edges
    # must detect the dual-source misidentification cleanly.
    atlas = {
        'ids': [f'V{i}' for i in range(12)],
        'populations': [f'P{i}' for i in range(12)],
        'taxonomy_input': False,
        'sources': {},
    }
    for src in ('nuc', 'org'):
        edges = []
        # V0 links cleanly to V1, V2, V3 (SpA) with high enrichment
        for b in (1, 2, 3):
            edges.append({'a': 0, 'b': b, 'status': 'repeatable', 'relative_enrichment': 5.0})
        # Coarse clade unit spans both SpA and SpB (0..7)
        units = [{'id': f'{src}-U01', 'status': 'repeatable', 'members': list(range(8))}]
        atlas['sources'][src] = {'status': 'fitted', 'active': list(range(12)), 'edges': edges, 'units': units}

    meta = []
    for i in range(12):
        sp = 'Genus spA' if i < 4 else ('Genus spB' if i < 8 else 'Genus spC')
        meta.append({'reviewed_name': sp, 'voucher': f'V{i}'})
    # Mislabel V0 (truly spA in both sources) as spB
    meta[0]['reviewed_name'] = 'Genus spB'

    aud = audit_patchwork_database(atlas, meta)
    mis = aud['putative_voucher_misidentifications']
    assert len(mis) == 1
    assert mis[0]['material'] == 0
    assert mis[0]['annotated_species'] == 'Genus spB'
    assert mis[0]['embedded_in_species'] == 'Genus spA'
    assert set(mis[0]['supporting_sources']) == {'nuc', 'org'}

