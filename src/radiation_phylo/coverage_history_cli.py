"""One invocation for the coverage-first experimental history repair."""
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from .coverage_history import CoverageConfig,fit
from .unified_history_cli import read_npz,json_text,report_html,timed_newick


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--outgroup',type=int);p.add_argument('--seed',type=int,default=862031)
    p.add_argument('--pair-refine',type=int,default=10000);p.add_argument('--source-refine',type=int,default=8)
    p.add_argument('--power',type=int,default=6);p.add_argument('--evaluation-power',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();batches,labels=read_npz(a.data)
    out=Path(a.out)
    if out.exists():raise ValueError('Output directory already exists')
    cfg=CoverageConfig(seed=a.seed,pair_refine=a.pair_refine,source_refine=a.source_refine,power=a.power,evaluation_power=a.evaluation_power)
    with threadpool_limits(a.threads):r=fit(batches,material_ids=labels,outgroup=a.outgroup,config=cfg,progress=print)
    out.mkdir(parents=True)
    (out/'result.json').write_text(json_text(r),encoding='utf8')
    chosen=r['candidates'][r['selected']]
    (out/'scaffold.nwk').write_text(timed_newick(chosen['history'],labels),encoding='utf8')
    (out/'report.html').write_text(report_html(r,title='统一联系—历史：覆盖修复版'),encoding='utf8')
    print('Saved',out/'report.html')


if __name__=='__main__':main()
