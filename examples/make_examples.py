"""Create small deterministic artificial alignments; these are not biological truth."""
from pathlib import Path
import argparse
import json
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=str(Path(__file__).parent))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261120)
    ids = np.array([f'sample_{i+1:02}' for i in range(12)])
    ancestor = rng.integers(0, 4, 144, dtype=np.uint8)
    cp = np.tile(ancestor, (12, 1))
    its = cp.copy()
    for group in range(3):
        members = slice(4*group, 4*group+4)
        positions = np.arange(group*12, group*12+12)
        cp[members, positions] = (cp[members, positions]+1) % 4
        its[members, positions+36] = (its[members, positions+36]+1) % 4
    its[[3,4]] = its[[4,3]]
    # Nested pair motifs make the line-detail demonstration nonempty, while
    # broad group motifs demonstrate overlapping diagnostic units.
    for matrix in (cp,its):
        for pair in range(6):
            members = slice(2*pair, 2*pair+2)
            positions = np.arange(72+pair*6, 78+pair*6)
            matrix[members,positions] = (matrix[members,positions]+1) % 4
    for matrix in (cp,its):
        for i in range(12):
            j = int(rng.integers(120,144))
            matrix[i,j] = (int(matrix[i,j])+1) % 4
    its[10:] = 4
    np.savez_compressed(out/'paired_sources.npz',ids=ids,cp=cp,ITS=its,
        populations=ids,sampling_blocks=ids)
    meta = {identity:dict(reviewed_name=f'Demo group {i//4+1}',voucher=f'V{i+1:03}',
        study='Artificial sequence example',population_id=identity) for i,identity in enumerate(ids)}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    for source,x in [('cp',cp),('ITS',its)]:
        text='\n'.join('>'+identity+'\n'+''.join('ACGTN'[int(b)] for b in row)
                       for identity,row in zip(ids,x))+'\n'
        (out/(source+'.fasta')).write_text(text,encoding='ascii')
    dna=[]
    for k in range(8):
        a=rng.integers(0,4,80,dtype=np.uint8)
        x=np.tile(a,(6,1))
        for i in range(6):
            sites=np.arange((i//2)*6,(i//2)*6+6)
            x[i,sites]=(x[i,sites]+1)%4
            j=int(rng.integers(30,80));x[i,j]=(int(x[i,j])+1)%4
        dna.append(x)
    np.savez_compressed(out/'independent_regions.npz',dna=np.asarray(dna),ids=ids[:6])
    print('Wrote deterministic artificial example inputs to',out)


if __name__=='__main__':
    main()
