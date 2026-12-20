"""Unified installation entry point for connections, backbones and reports."""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import re
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import __version__
from .software_io import load_dataset, metadata_for, prepare_fasta, atomic_json, digest, code_fingerprint
from .software_report import write_workbench


def protocol(out, value):
    value = dict(value, code_fingerprint=code_fingerprint())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != value:
        raise ValueError('Input, metadata or configuration changed; choose a new output directory')
    atomic_json(path, value)
    return out


def run_roef(data, *, out, metadata=None, replicates=64, seed=871106, minimum_bases=20, threads=1):
    from .roef_atlas import build_atlas
    from .roef_connections import fit_connections, save_connections
    if not data.sources:
        raise ValueError('ROEF requires named 2D source matrices; use prepare or add named sources to NPZ')
    if replicates < 1 or minimum_bases < 1 or threads < 1:
        raise ValueError('Replicates, minimum bases and threads must be positive')
    records = metadata_for(data.ids, metadata)
    out = protocol(out, dict(version=__version__, input_sha256=data.input_sha256,
        source_names=list(data.sources), metadata_digest=digest(records),
        replicates=replicates, seed=seed, minimum_bases=minimum_bases))
    if (out / 'atlas.json').exists():
        return json.loads((out / 'atlas.json').read_text(encoding='utf8'))
    start = time.perf_counter()
    combined = None
    with threadpool_limits(threads):
        for j, (name, x) in enumerate(data.sources.items()):
            safe = re.sub(r'[^A-Za-z0-9_.-]', '_', name)[:40] + '_' + hashlib.sha256(name.encode()).hexdigest()[:8]
            checkpoint = out / 'source_checkpoints' / (safe + '.json')
            if checkpoint.exists():
                result = json.loads(checkpoint.read_text(encoding='utf8'))
            else:
                result = build_atlas({name: x}, data.ids, populations=data.populations,
                    sampling_blocks=data.sampling_blocks, replicates=replicates, seed=seed+j,
                    minimum_bases=minimum_bases, progress=print)
                active = result['sources'][name]['active']
                if len(active) >= 4 and len(set(data.populations[active])) >= 4:
                    model = fit_connections(x[active], populations=data.populations[active])
                    model_dir = out / 'models'
                    model_dir.mkdir(exist_ok=True)
                    save_connections(model_dir / (safe + '.npz'), model)
                    atomic_json(model_dir / (safe + '.json'), dict(source=name,
                        ids=[data.ids[i] for i in active], training_alignment_columns=x.shape[1]))
                atomic_json(checkpoint, result)
            if combined is None:
                combined = dict(result, sources={})
            combined['sources'].update(result['sources'])
            atomic_json(out / 'checkpoint.json', dict(completed_sources=list(combined['sources'])))
    combined['metadata'] = records
    combined['version'] = __version__
    combined['seconds'] = time.perf_counter()-start
    combined['source_refit_seeds'] = {s:seed+j for j,s in enumerate(data.sources)}
    atomic_json(out / 'atlas.json', combined)
    write_workbench(out / 'report.html', atlas=combined)
    return combined


def backbone_config(a):
    from .backbone import BackboneConfig
    return BackboneConfig(initial_panels=a.panels, stages=a.stages, added_panels=a.added_panels,
        rounds=a.rounds, order=a.order, seed=a.seed, threads=a.threads,
        search_mode=a.search_mode, pair_start=a.pair_start)


def run_analysis(a):
    data = load_dataset(a.data, a.sources)
    config = backbone_config(a)
    out = protocol(a.out, dict(version=__version__, input_sha256=data.input_sha256,
        sources=list(data.sources), tree_mode=a.tree_mode, outgroup=a.outgroup,
        replicates=a.replicates, minimum_bases=a.minimum_bases, seed=a.seed,
        metadata_digest=digest(metadata_for(data.ids, a.metadata)),
        configuration=asdict(config), representatives=a.representatives))
    atlas = run_roef(data, out=out / 'roef', metadata=a.metadata, replicates=a.replicates,
        seed=a.seed, minimum_bases=a.minimum_bases, threads=a.threads) if data.sources else None
    trees = {}
    omitted = {}
    from .backbone import fit
    if a.tree_mode == 'combined':
        trees['combined'] = fit(data.regions, data.ids, out=out / 'backbone', populations=data.populations,
                               outgroup=a.outgroup, config=config, representatives=a.representatives)
    elif a.tree_mode == 'per-source':
        for j, (source, x) in enumerate(data.sources.items()):
            active = np.flatnonzero((x < 4).sum(1) >= a.minimum_bases)
            if len(set(data.populations[active])) < 4:
                omitted[source] = 'Fewer than four represented units with sufficient observed bases'
                continue
            labels = [data.ids[i] for i in active]
            if a.outgroup is not None and a.outgroup not in labels:
                raise ValueError(f'Outgroup is not observed sufficiently in source {source}')
            trees[source] = fit([x[active]], labels, out=out / 'backbones' / f'source_{j+1}',
                populations=data.populations[active], outgroup=a.outgroup,
                config=config, representatives=a.representatives)
    write_workbench(out / 'report.html', atlas=atlas, backbones=trees)
    atomic_json(out / 'result.json', dict(version=__version__, materials=len(data.ids),
        populations=len(set(data.populations)), sources=list(data.sources),
        tree_mode=a.tree_mode, backbone_sources=list(trees), omitted_backbones=omitted,
        taxonomy_in_fitting=False, report='report.html', roef='roef/atlas.json' if atlas else None,
        classification='post-fit evidence checklist; no automatic species renaming'))
    print('Saved', out / 'report.html')


def query(a):
    from .roef_connections import load_connections
    data = load_dataset(a.data, [a.source])
    model = load_connections(a.model)
    reference = json.loads(Path(a.model).with_suffix('.json').read_text(encoding='utf8'))
    if reference['source'] != a.source:
        raise ValueError('Query source differs from the reference model')
    exclude = data.populations if a.exclude_matching_population else None
    r = model.query(data.sources[a.source], budget=None, exclude_populations=exclude)
    result = []
    for j, identity in enumerate(data.ids):
        eligible = np.isfinite(r['log_evidence'][j])
        ranked = sorted(np.flatnonzero(eligible), key=lambda i:-r['weights'][j,i])[:a.top]
        result.append(dict(id=identity, references=[dict(id=reference['ids'][i],
            score=r['log_evidence'][j,i], weight=r['weights'][j,i],
            comparable_variable_positions=int(r['overlap'][j,i])) for i in ranked]))
    atomic_json(Path(a.out) / 'queries.json', dict(source=a.source, samples=result,
        weight_meaning='reference model weights; not ancestry fractions', all_source_positions=True))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve advanced, separately validated interfaces behind a common command.
    if argv and argv[0] in ('history', 'predict'):
        from . import coverage_history_cli, roef_dr_cli
        sys.argv = [sys.argv[0], *argv[1:]]
        return (coverage_history_cli if argv[0]=='history' else roef_dr_cli).main()
    parser = argparse.ArgumentParser(description='Sample-level genetic connections, global backbones and classification evidence')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Convert aligned FASTA sources to validated NPZ')
    p.add_argument('--fasta', action='append', required=True, metavar='SOURCE=FILE')
    p.add_argument('--metadata'); p.add_argument('--out', required=True)
    p.add_argument('--mask-gaps-radius', type=int)
    for command in ('roef', 'backbone', 'analyze'):
        p = sub.add_parser(command, help={'roef':'Discover connections and feature units',
            'backbone':'Fit one global regional backbone', 'analyze':'Generate an integrated offline workbench'}[command])
        p.add_argument('--data', required=(command != 'roef'))
        p.add_argument('--sources', nargs='+')
        p.add_argument('--out', required=True); p.add_argument('--metadata')
        p.add_argument('--threads', type=int, default=1); p.add_argument('--seed', type=int, default=61106)
        if command == 'roef':
            p.add_argument('--multisignal-fasta', action='append', metavar='SOURCE=FILE',
                help='Run multi-signal ROEF (SNPs + IUPAC ambiguity + SIC indels) directly on aligned FASTAs')
            p.add_argument('--min-indel-length', type=int, default=2,
                help='Minimum internal indel length in bp for Simple Indel Coding (default 2 filters 1-bp homopolymer slippage)')
            p.add_argument('--gap-radius', type=int, default=1,
                help='Mask SNP/IUPAC base calls within this radius of alignment gaps (default 1)')
        if command != 'backbone':
            p.add_argument('--replicates', type=int, default=64)
            p.add_argument('--minimum-bases', type=int, default=20)
        if command != 'roef':
            p.add_argument('--outgroup', help='Observed material ID; omit for root-marginalized source trees')
            p.add_argument('--panels', type=int, default=512)
            p.add_argument('--stages', type=int, default=2)
            p.add_argument('--added-panels', type=int, default=96)
            p.add_argument('--rounds', type=int, default=32)
            p.add_argument('--order', type=int, default=3)
            p.add_argument('--search-mode', choices=['nni', 'nni-spr'], default='nni-spr')
            p.add_argument('--pair-start', action='store_true', help='Add the frozen pair-model initializer used by the benchmark')
            p.add_argument('--representatives', choices=['require-unique', 'best-covered'], default='require-unique')
        if command == 'analyze':
            p.add_argument('--tree-mode', choices=['per-source','combined','none'], default='per-source')
    p = sub.add_parser('multilocus', help='Discover multi-locus (K>>2) overlapping ROEF factors and reticulation hotspots')
    p.add_argument('--data', required=True); p.add_argument('--sources', nargs='+')
    p.add_argument('--out', required=True); p.add_argument('--outgroup')
    p.add_argument('--minimum-bases', type=int, default=20)
    p.add_argument('--min-support-loci', type=int, default=3)
    p.add_argument('--min-gcf', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=20261220)
    p = sub.add_parser('audit', help='Post-fit curatorial audit of a fitted ROEF atlas against taxon metadata')
    p.add_argument('--atlas', required=True); p.add_argument('--metadata')
    p.add_argument('--out', required=True); p.add_argument('--min-enrichment', type=float, default=3.0)
    p = sub.add_parser('query', help='Query a saved source-local reference model with new samples')
    p.add_argument('--model', required=True); p.add_argument('--data', required=True)
    p.add_argument('--source', required=True); p.add_argument('--out', required=True)
    p.add_argument('--top', type=int, default=5); p.add_argument('--exclude-matching-population', action='store_true')
    sub.add_parser('history', help='Advanced small-target complete-likelihood history model (history --help)')
    sub.add_parser('predict', help='Advanced ROEF-DR cross-source prediction (predict --help)')
    a = parser.parse_args(argv)
    try:
        if getattr(a, 'threads', 1) < 1:
            raise ValueError('Threads must be positive')
        if a.command == 'prepare':
            print(prepare_fasta(a.fasta, a.out, a.metadata, a.mask_gaps_radius))
        elif a.command == 'roef':
            if a.multisignal_fasta:
                from Bio import SeqIO
                from .roef_multisignal import encode_multisignal_alignment, build_multisignal_atlas
                raw_by_src = {}; ids = []
                for spec in a.multisignal_fasta:
                    if '=' not in spec:
                        raise ValueError('Use --multisignal-fasta SOURCE=aligned.fasta')
                    sname, fname = spec.split('=', 1)
                    recs = {r.id: str(r.seq).upper() for r in SeqIO.parse(fname, 'fasta')}
                    if not recs or len({len(v) for v in recs.values()}) != 1:
                        raise ValueError(f'{sname}: equal-length nonempty FASTA alignment required')
                    raw_by_src[sname] = recs
                    for rid in recs:
                        if rid not in ids:
                            ids.append(rid)
                meta = metadata_for(ids, a.metadata)
                pops = np.array([r.get('population_id', i) for i, r in zip(ids, meta)], dtype=str)
                sblocks = np.array([r.get('sampling_block', r.get('population_id', i)) for i, r in zip(ids, meta)], dtype=str)
                enc_sources = {}
                for sname, recs in raw_by_src.items():
                    L = len(next(iter(recs.values())))
                    mat = np.array([list(recs.get(i, '?' * L)) for i in ids])
                    enc_sources[sname] = encode_multisignal_alignment(
                        mat, source_name=sname, gap_radius=a.gap_radius, min_indel_length=a.min_indel_length
                    )
                out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
                atlas = build_multisignal_atlas(enc_sources, ids, populations=pops, sampling_blocks=sblocks,
                                                replicates=a.replicates, seed=a.seed, minimum_bases=a.minimum_bases)
                atlas['metadata'] = meta
                atomic_json(out_dir / 'atlas.json', atlas)
                print('Saved', out_dir / 'atlas.json')
            else:
                if not a.data:
                    raise ValueError('roef requires --data or --multisignal-fasta')
                data = load_dataset(a.data, a.sources)
                run_roef(data, out=a.out, metadata=a.metadata, replicates=a.replicates,
                         seed=a.seed, minimum_bases=a.minimum_bases, threads=a.threads)
                print('Saved', Path(a.out) / 'report.html')
        elif a.command == 'multilocus':
            from .roef_multilocus import discover_multilocus_roef
            data = load_dataset(a.data, a.sources)
            res = discover_multilocus_roef(data.regions, data.ids, populations=data.populations,
                outgroup=a.outgroup, minimum_bases=a.minimum_bases,
                min_support_loci=a.min_support_loci, min_gcf=a.min_gcf, seed=a.seed)
            out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(out_dir / 'multilocus_roef.json', res)
            print('Saved', out_dir / 'multilocus_roef.json')
        elif a.command == 'audit':
            from .roef_audit import audit_patchwork_database
            atlas = json.loads(Path(a.atlas).read_text(encoding='utf8'))
            meta = metadata_for(atlas['ids'], a.metadata) if a.metadata else atlas.get('metadata')
            res = audit_patchwork_database(atlas, meta, min_enrichment=a.min_enrichment)
            out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(out_dir / 'audit.json', res)
            print('Saved', out_dir / 'audit.json')
        elif a.command == 'analyze':
            run_analysis(a)
        elif a.command == 'backbone':
            from .backbone import fit
            data = load_dataset(a.data, a.sources)
            result = fit(data.regions, data.ids, out=a.out, populations=data.populations,
                outgroup=a.outgroup, config=backbone_config(a), representatives=a.representatives)
            write_workbench(Path(a.out) / 'report.html', backbones={'combined':result})
            print('Saved', Path(a.out) / 'backbone.nwk')
        elif a.command == 'query':
            if a.top < 1:
                raise ValueError('top must be positive')
            query(a)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))


def roef_main():
    main(['roef', *sys.argv[1:]])


def backbone_main():
    main(['backbone', *sys.argv[1:]])


if __name__ == '__main__':
    main()
