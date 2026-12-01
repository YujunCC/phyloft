"""Portable data validation and atomic outputs for the installable workflow."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import re
import numpy as np

RESERVED = {'ids', 'populations', 'sampling_blocks', 'dna', 'region_blocks'}


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.part')
    with temporary.open('w', encoding='utf8') as stream:
        json.dump(plain(value), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf8')).hexdigest()


def code_fingerprint():
    root = Path(__file__).parent
    return digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(root.rglob('*.py'))})


def validate_matrix(value, name='DNA'):
    x = np.asarray(value)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isin(x, range(5)).all():
        raise ValueError(f'{name}: expected a nonempty material x position matrix, ACGT=0..3, missing=4')
    return x.astype(np.uint8, copy=False)


def identities(values, n, name):
    a = np.asarray(values).astype(str)
    if a.shape != (n,) or any(not v.strip() for v in a):
        raise ValueError(f'{name}: one nonempty identity per material required')
    return a


@dataclass
class Dataset:
    ids: list
    populations: np.ndarray
    sampling_blocks: np.ndarray
    sources: dict
    regions: list
    region_blocks: list
    input_sha256: str


def load_dataset(path, sources=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if 'ids' not in z:
            raise ValueError('NPZ requires unique ids')
        raw_ids = np.asarray(z['ids'])
        if raw_ids.ndim != 1:
            raise ValueError('ids must be a one-dimensional string array')
        ids = raw_ids.astype(str).tolist()
        if not ids or len(set(ids)) != len(ids) or any(not v.strip() for v in ids):
            raise ValueError('Material IDs must be nonempty and unique')
        n = len(ids)
        pop = identities(z['populations'] if 'populations' in z else ids, n, 'populations')
        sampling = identities(z['sampling_blocks'] if 'sampling_blocks' in z else pop, n, 'sampling_blocks')
        if any(len(set(sampling[pop == group])) != 1 for group in set(pop)):
            raise ValueError('Every repeated identity must belong to exactly one sampling block')
        names = sources if sources is not None else [k for k in z.files if k not in RESERVED]
        matrices = {}
        for name in names:
            if name in RESERVED or name not in z:
                raise ValueError(f'Unknown DNA source: {name}')
            x = validate_matrix(z[name], name)
            if len(x) != n:
                raise ValueError(f'{name}: source rows must match ids')
            matrices[name] = x
        if 'dna' in z:
            dna = z['dna']
            if dna.ndim != 3 or dna.shape[1] != n or not len(dna):
                raise ValueError('dna must have shape region x material x position')
            rows = [validate_matrix(row, 'dna') for row in dna]
            blocks = identities(z['region_blocks'] if 'region_blocks' in z else
                                [f'region_{i+1}' for i in range(len(rows))], len(rows), 'region_blocks')
        else:
            rows = list(matrices.values())
            blocks = np.asarray(list(matrices))
        grouped = {}
        for block, row in zip(blocks, rows):
            grouped.setdefault(str(block), []).append(row)
        regions = [np.concatenate(parts, axis=1) for parts in grouped.values()]
        if not matrices and not regions:
            raise ValueError('NPZ has no DNA sources or regions')
    return Dataset(ids, pop, sampling, matrices, regions, list(grouped),
                   hashlib.sha256(path.read_bytes()).hexdigest())


def metadata_for(ids, path=None):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig')) if path else {}
    if not isinstance(data, dict):
        raise ValueError('Metadata must be a JSON object keyed by material ID')
    result = []
    for identity in ids:
        row = data.get(identity, {})
        if not isinstance(row, dict):
            raise ValueError('Each metadata entry must be an object')
        row = dict(reviewed_name=identity, voucher='', study='') | row
        for key in ('reviewed_name', 'voucher', 'study'):
            if not isinstance(row[key], str):
                raise ValueError(f'Metadata {key} must be a string')
        result.append(row)
    return result


def prepare_fasta(assignments, output, metadata=None, gap_radius=None):
    from Bio import SeqIO
    from .roef_observations import local_call_mask
    names = {}
    ids = []
    for assignment in assignments:
        if '=' not in assignment:
            raise ValueError('Use --fasta SOURCE=aligned.fasta')
        name, filename = assignment.split('=', 1)
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) or name in RESERVED or name in names:
            raise ValueError('Source names must be unique identifiers, excluding reserved NPZ fields')
        rows = {}
        for record in SeqIO.parse(filename, 'fasta'):
            if record.id in rows:
                raise ValueError(f'{name}: duplicate FASTA ID {record.id}')
            rows[record.id] = str(record.seq).upper()
            if record.id not in ids:
                ids.append(record.id)
        if not rows or len({len(v) for v in rows.values()}) != 1 or not len(next(iter(rows.values()))):
            raise ValueError(f'{name}: FASTA must contain a nonempty alignment of equal-length sequences')
        names[name] = rows
    meta = metadata_for(ids, metadata)
    payload = dict(ids=np.asarray(ids),
                   populations=np.asarray([r.get('population_id', identity) for identity, r in zip(ids, meta)]),
                   sampling_blocks=np.asarray([r.get('sampling_block', r.get('population_id', identity))
                                               for identity, r in zip(ids, meta)]))
    lookup = {base: i for i, base in enumerate('ACGT')}
    for name, records in names.items():
        length = len(next(iter(records.values())))
        chars = np.array([list(records.get(i, '?' * length)) for i in ids])
        array = np.array([[lookup.get(c, 4) for c in row] for row in chars], dtype=np.uint8)
        if gap_radius is not None:
            if gap_radius < 0:
                raise ValueError('Gap radius must be nonnegative')
            array[~local_call_mask(chars, gap_radius=gap_radius)] = 4
        payload[name] = array
    output = Path(output)
    if output.exists():
        raise ValueError('Output already exists; choose a new NPZ path')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        np.savez_compressed(stream, **payload)
    load_dataset(output)
    atomic_json(output.with_suffix('.metadata.json'), dict(zip(ids, meta)))
    return output
