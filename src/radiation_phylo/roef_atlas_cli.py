"""Build a standalone classification-assistance atlas from aligned sources."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .roef_atlas import build_atlas
from .roef_atlas_report import write_report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='NPZ with ids, optional populations and sampling_blocks, and source matrices')
    p.add_argument('--sources',nargs='+',required=True)
    p.add_argument('--metadata',help='JSON mapping material IDs to display-only fields')
    p.add_argument('--out',required=True)
    p.add_argument('--replicates',type=int,default=64)
    p.add_argument('--minimum-bases',type=int,default=20)
    a=p.parse_args()
    if a.replicates<1:raise ValueError('At least one population refit required')
    destination=Path(a.out)
    if (destination/'atlas.json').exists():raise ValueError('Choose a new output directory to preserve previous results')
    with np.load(a.data,allow_pickle=False) as z:
        ids=z['ids'].astype(str).tolist();groups=z['populations'].astype(str) if 'populations' in z else ids
        sampling=z['sampling_blocks'].astype(str) if 'sampling_blocks' in z else groups
        sources={s:z[s] for s in a.sources}
    with threadpool_limits(1):
        atlas=build_atlas(sources,ids,populations=groups,sampling_blocks=sampling,replicates=a.replicates,
            minimum_bases=a.minimum_bases,progress=print)
    if a.metadata:
        meta=json.loads(Path(a.metadata).read_text(encoding='utf8'))
        atlas['metadata']=[dict(reviewed_name=i,voucher='',study='',**{})|meta.get(i,{}) for i in ids]
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'atlas.json').write_text(json.dumps(atlas,ensure_ascii=False,indent=2),encoding='utf8')
    write_report(atlas,destination/'report.html')
    (destination/'manifest.json').write_text(json.dumps(dict(input=str(Path(a.data).resolve()),
        input_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),sources=a.sources,
        materials=len(ids),populations=len(set(groups)),sampling_blocks=len(set(sampling)),replicates=a.replicates,
        taxonomy_input=False,history_model_used=False),ensure_ascii=False,indent=2),encoding='utf8')
    print(destination/'report.html')


if __name__=='__main__':main()
