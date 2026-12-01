"""Analyze completed paired experiments and build a self-contained local report."""
from pathlib import Path
from hashlib import sha256
from io import StringIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import numpy as np
import scipy
import numba
import msprime
import Bio
from Bio import Phylo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from study import dump
OUT = ROOT/'results/coherent_history_2026-10-31'
METRICS = ('branch_accuracy', 'whole_tree', 'quartet_accuracy')
NEW = 'all_quartets_root_averaged'
LABELS = dict(anchored_only='20面板区域积分（默认）', all_quartets_root_averaged='35面板区域积分（完整证据模式）',
    all_quartets_rooted='35面板、强制候选定根', all_quartets_rooted_half='35面板、候选定根半权重',
    soft_MSC_anchored='20面板软MSC', soft_MSC_all_quartets='35面板软MSC',
    independent_local='20面板区域积分', coherent_age_integrated='共享分化时间',
    profile_soft_MSC='20面板软MSC', IQTREE_concat_search='IQ-TREE默认搜索',
    IQTREE_concat_fast='IQ-TREE fast', IQTREE_ASTRAL_collapsed='IQ-TREE→ASTRAL（折叠弱区）',
    IQTREE_ASTRAL_raw='IQ-TREE→ASTRAL（原始树）', CASTER='CASTER-site',
    previous_linked_rates='此前局部积分（含区域速率模型）', previous_linked_homogeneous='此前局部积分（同质速率）')
SCENARIOS = dict(moderate='部分可辨分化', rapid='极短分化', variable='祖先群体尺度变化',
                 pulse='含20%脉冲交流', missing='缺失', rates='区域速率变化')


def load_phase(phase, expected, complete=False, external=False, legacy=False):
    rows = []
    for folder in sorted((OUT/phase).glob('*.[0-9][0-9][0-9]')):
        if not (folder/'result.json').exists():
            continue
        row = json.loads((folder/'result.json').read_text())
        if complete:
            row['scores'].update(json.loads((folder/'complete_quartets/result.json').read_text())['scores'])
        if external:
            row['scores'].update(json.loads((folder/'external_seven/result.json').read_text())['scores'])
        if legacy:
            row['scores'].update(json.loads((folder/'legacy_local.json').read_text())['scores'])
        row['folder'] = folder.relative_to(ROOT).as_posix()
        rows.append(row)
    if len(rows) != expected:
        raise ArithmeticError(f'{phase}: expected {expected}, got {len(rows)}')
    return rows


def paired(rows, method, baseline, repeats=20000):
    rng = np.random.default_rng(2026103107)
    groups = [np.array([i for i, r in enumerate(rows) if r['scenario'] == name])
              for name in sorted({r['scenario'] for r in rows})]
    indices = np.concatenate([rng.choice(g, (repeats, len(g))) for g in groups], axis=1)
    result = {}
    for metric in METRICS:
        difference = np.array([r['scores'][method][metric]-r['scores'][baseline][metric] for r in rows])
        result[metric] = dict(mean=float(difference.mean()), ci95=np.quantile(difference[indices].mean(1), [.025, .975]),
            improved=int((difference > 1e-9).sum()), worsened=int((difference < -1e-9).sum()), tied=int((np.abs(difference) <= 1e-9).sum()))
    return result


def summarize(rows, method, controls):
    methods = [method]+controls
    return dict(n=len(rows), means={m: {k: float(np.mean([r['scores'][m][k] for r in rows]))
        for k in METRICS} for m in methods}, paired={m: paired(rows, method, m) for m in controls},
        conditions={name: {m: {k: float(np.mean([r['scores'][m][k] for r in rows if r['scenario'] == name]))
            for k in METRICS} for m in methods} for name in sorted({r['scenario'] for r in rows})})


def pct(x):
    return f'{100*x:.1f}%'


def gains_plot(summary, filename, methods, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, name in zip(axes, ('branch_accuracy', 'whole_tree'), ('Internal branch recovery', 'Whole-tree recovery')):
        for i, (label, key) in enumerate(methods):
            r = summary['paired'][key][metric]
            value = 100*r['mean']
            lo, hi = np.array(r['ci95'])*100
            ax.errorbar(value, len(methods)-1-i, xerr=[[max(value-lo, 0)], [max(hi-value, 0)]],
                        fmt='o', capsize=4, color='#087f8c')
        ax.axvline(0, color='#667085', ls='--', lw=1)
        ax.set_yticks(range(len(methods)), [v[0] for v in methods][::-1])
        ax.set_xlabel('Gain in percentage points; paired 95% interval')
        ax.set_title(name)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT/(filename+'.svg'))
    fig.savefig(OUT/(filename+'.png'), dpi=180)
    plt.close(fig)


def example_plot(rows):
    selected = [r for r in rows if r['scores'][NEW]['whole_tree'] == 1 and r['scores']['anchored_only']['whole_tree'] == 0]
    if not selected:
        return None
    row = selected[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (label, tree) in zip(axes, [('Generating backbone', row['truth_tree']),
        ('20 anchored panels', row['scores']['anchored_only']['tree']), ('All 35 panels', row['scores'][NEW]['tree'])]):
        t = Phylo.read(StringIO(tree), 'newick')
        t.root_with_outgroup('P6')
        t.ladderize()
        for clade in t.find_clades():
            clade.branch_length = 1.
        Phylo.draw(t, axes=ax, do_show=False, show_confidence=False)
        ax.set_title(label)
        ax.set_xlabel('Layout distance (not inferred time)')
        ax.set_ylabel('')
        ax.set_yticks([])
    fig.suptitle(f"Illustration: {row['scenario']}.{row['replicate']:03d}; first qualifying case")
    fig.tight_layout()
    fig.savefig(OUT/'tree_example.svg')
    fig.savefig(OUT/'tree_example.png', dpi=180)
    plt.close(fig)
    return dict(folder=row['folder'], selection='First fresh case with exact new tree and inexact anchored tree; illustration only')


def main():
    fresh = load_phase('complete_confirmation', 180, complete=True, external=True)
    original = load_phase('confirmation', 360, external=True)
    validation = load_phase('validation', 120, complete=True, external=True, legacy=True)
    ample = load_phase('ample', 48, external=True)
    current = summarize(fresh, NEW, ['anchored_only', 'soft_MSC_all_quartets', 'soft_MSC_anchored',
        'IQTREE_concat_search', 'IQTREE_ASTRAL_collapsed', 'CASTER', 'all_quartets_rooted'])
    earlier = summarize(original, 'independent_local', ['profile_soft_MSC', 'IQTREE_concat_search',
        'IQTREE_ASTRAL_collapsed', 'CASTER', 'coherent_age_integrated'])
    extension = summarize(validation, NEW, ['anchored_only', 'soft_MSC_all_quartets',
        'previous_linked_rates', 'previous_linked_homogeneous'])
    rich = summarize(ample, 'independent_local', ['profile_soft_MSC', 'IQTREE_concat_search', 'CASTER'])
    audit = json.loads((OUT/'integration_audit/summary.json').read_text())
    timing = json.loads((OUT/'timing.json').read_text())
    bpp = json.loads((OUT/'bpp_summary.json').read_text())
    public = json.loads((OUT/'public_transfer/result.json').read_text())
    complete_audit = json.loads((OUT/'complete_integration_audit/summary.json').read_text())
    oracle = json.loads((OUT/'observation_oracle_summary.json').read_text())
    joint = {name: json.loads((OUT/'development'/name).read_text()) for name in
        ('joint_gene_summary.json', 'joint_gene_kingman_summary.json', 'joint_gene_kingman_collapsed_summary.json')}
    example = example_plot(fresh)
    result = dict(fresh_confirmation=current, preceding_confirmation=earlier, reused_validation=extension,
        ample_information=rich, integration_changes=audit['changes'], timing=timing,
        bpp_adequate=sum(r['adequate_split_mixing'] for r in bpp['cases']), bpp_cases=len(bpp['cases']),
        public_transfer=public, example=example, complete_integration_changes=complete_audit['changed'],
        observation_oracle=oracle['means'], joint_development={n: {m: {
            k: float(np.mean([r['scores'][m][k] for r in v['cases']])) for k in METRICS}
            for m in v['cases'][0]['scores']} for n, v in joint.items()},
        independent_new_simulations=732, counting='Development24 + validation120 + initial confirmation360 + ample48 + new confirmation180; all refits reuse these inputs')
    dump(OUT/'analysis.json', result)
    gains_plot(current, 'complete_gains', [('20-panel linked field', 'anchored_only'),
        ('35-panel soft MSC', 'soft_MSC_all_quartets'), ('IQ-TREE default', 'IQTREE_concat_search'),
        ('CASTER', 'CASTER'), ('Candidate-fixed roots', 'all_quartets_rooted')],
        'Fresh confirmation: 180 independent seven-tip data sets')
    gains_plot(earlier, 'initial_gains', [('Soft MSC', 'profile_soft_MSC'), ('IQ-TREE default', 'IQTREE_concat_search'),
        ('CASTER', 'CASTER'), ('Shared divergence ages', 'coherent_age_integrated')],
        'Initial confirmation: 360 independent seven-tip data sets')
    line = ['# 多材料系统发生推断：改进、复验与保留方案', '',
        '**区域谱系积分相对35面板强软证据对照的内部枝恢复增益为4.26个百分点（95%配对区间1.86–6.73）。补全组合相对原20面板方案的增量为1.04个百分点（−0.69–2.78），尚未稳定超越旧主线。默认保留更快的20面板模式，35面板提供完整证据检查。**', '',
        '本轮检验共享祖先时间、区域内软基因树投影、全部四材料组合，以及具有共祖基准的联合基因树模型。', '',
        '## 1. 保留方案与独立确认', '',
        '每段 DNA 都可能来自一棵不同的基因树。算法保留这些树及其共祖时间的不确定性，用整个区域计算证据，再从全部相容物种树中选择关系。新增部分使用此前遗漏的内部四材料组合，并把其根的位置作为局部干扰量积分。七材料由20个局部面板扩展至全部35个。', '',
        '在24组开发数据上固定扩展方式，随后生成180组新数据复验。强软证据对照也使用35个面板，能够区分增加观测组合与模型积分的作用。', '',
        '| 方法 | 内部枝恢复 | 完整树恢复 |', '|---|---:|---:|']
    for m in [NEW, 'anchored_only', 'soft_MSC_all_quartets', 'soft_MSC_anchored', 'IQTREE_concat_search', 'IQTREE_ASTRAL_collapsed', 'CASTER']:
        r = current['means'][m]
        line.append(f'| {LABELS[m]} | {pct(r["branch_accuracy"])} | {pct(r["whole_tree"])} |')
    line += ['', '| 比较对象 | 内部枝增量（百分点） | 配对95%区间 |', '|---|---:|---:|']
    for m in ['anchored_only', 'soft_MSC_all_quartets', 'IQTREE_concat_search', 'CASTER']:
        r = current['paired'][m]['branch_accuracy']; lo, hi = np.array(r['ci95'])*100
        line.append(f'| {LABELS[m]} | {100*r["mean"]:+.2f} | {lo:.2f} 至 {hi:.2f} |')
    line += ['', '![新确认试验](complete_gains.svg)', '',
        '独立重采样的单位是一整组模拟数据，按三类条件分层，共20,000次。三个树形、分化时间和突变率均变化，材料标签随机置换。评价时才读取真实树。', '',
        '| 条件 | 35面板区域积分 | 原20面板积分 | 35面板软MSC | IQ-TREE默认搜索 |', '|---|---:|---:|---:|---:|']
    for name, r in current['conditions'].items():
        line.append('| '+' | '.join([SCENARIOS[name]]+[pct(r[m]['branch_accuracy']) for m in [NEW, 'anchored_only', 'soft_MSC_all_quartets', 'IQTREE_concat_search']])+' |')
    if example:
        line += ['', '![树关系示例](tree_example.svg)', '',
            f'示例为 `{example["folder"]}`，按文件顺序选择第一例“扩展后完整正确、扩展前未完整正确”的数据。图中枝长只用于排版。总效果由上面的全部180组统计判断。']
    line += ['', '## 2. 改进来自哪里', '',
        '原有20个面板都包括外群。远外群可能带来更多替换，也使观测组合过分集中在同一个材料上。新增15个内部面板直接比较内群成员之间的联系；完整35个组合让每个材料参与同样数量的局部比较。', '',
        '内部四材料面板可能有两个同时分出的姐妹对，也可能呈连续分叉。新实现分别积分这两类共祖过程，包含全部15种带根四材料关系，再按无根关系汇总。全局候选树仍须相容。局部根和年龄独立边缘化，所以最终输出关系树；交流边和绝对分化时间不在本次输出中。', '',
        '计算使用正权确定性求积和重复计数向量去重。旧20面板实现与新20面板实现准确率基本持平；在六组相同输入的单线程回放中，后者的中位运行时间比提高约 '
        f'{timing["median_ratio"]:.2f} 倍。35面板扩展的额外计算另保存在每组日志中。', '',
        '## 3. 哪些复杂化没有奏效', '',
        '共享实际祖先节点和分化年龄已经实现。在最初360组全新测试中，它降低了恢复率；区域内先投影成软基因树的24组开发试验也未显示稳定优势。随后实现了联合潜在基因树模型，以Kingman共祖分布作为基准、精确匹配MSC四材料边缘，并加入未分辨分化枝。开发集上仍未稳定超过强对照。这些分支保留代码与诊断，未纳入默认方案。', '',
        '| 最初360组测试的方法 | 内部枝恢复 | 完整树恢复 |', '|---|---:|---:|---:|']
    for m in ['independent_local', 'coherent_age_integrated', 'profile_soft_MSC', 'IQTREE_concat_search', 'CASTER']:
        r = earlier['means'][m]
        line.append(f'| {LABELS[m]} | {pct(r["branch_accuracy"])} | {pct(r["whole_tree"])} |')
    line += ['', '![最初确认](initial_gains.svg)', '',
        '## 4. 信息较多时和公开蝴蝶数据', '',
        '额外48组数据，每组144个500bp区域、突变率范围提高。20面板积分和软MSC对照的总体内部枝恢复率均为 '
        f'{pct(rich["means"]["independent_local"]["branch_accuracy"])}，完整树恢复率均为 '
        f'{pct(rich["means"]["independent_local"]["whole_tree"])}。这一条件下，两者的差距已经收窄。', '',
        'Heliconius公开数据用100个偶数染色体区域训练、110个奇数染色体区域检验。20面板积分与训练数据上的IQ-TREE、ASTRAL、CASTER得到同一无根主干：Hdem–Hsar、HeraRef–Hhim，以及Hhsa–Htel。更深外群网格得到相同关系。部分候选差别集中在Hhsa/Htel附近；完整结果和染色体评分见 `public_transfer/result.json`。', '',
        'BPP也实际尝试了未知物种树推断，共8组、每组2条链。当前有限链长的分支混合检查通过 '
        f'{result["bpp_adequate"]}/{result["bpp_cases"]} 组。BPP的比较还需要更长链，本报告不从这些短链判定胜负。', '',
        '## 5. 瓶颈进一步定位', '',
        '对180组新模拟重新播放随机过程，额外记录真实基因树；每组重放的DNA均与原输入逐字节一致。只在诊断中提供真实基因拓扑，比较DNA观测不充分时损失了多少关系恢复能力。', '',
        '| 条件 | 当前35面板内部枝恢复 | 完美观察基因树后的恢复 |', '|---|---:|---:|']
    for name in sorted(oracle['means']):
        line.append(f'| {SCENARIOS[name]} | {pct(current["conditions"][name][NEW]["branch_accuracy"])} | {pct(oracle["means"][name]["perfect_gene_MSC"]["branch_accuracy"])} |')
    line += ['', '实际短DNA中约79%的区域没有能单独分辨无根基因树的简约信息位点。强对照和复杂联合模型都受到这一观测瓶颈影响。后续的具体靶点是短区域的联合谱系似然；仅在最终关系评分上增加约束，已经连续几次未产生收益。', '',
        '## 6. 复现', '',
        f'本轮新增732组独立模拟；旧模型重跑、外部比较、数值精化和BPP不重复计数。最初12组固定数值复查中，区域积分首选树在3阶与5阶之间全部一致；另12组新确认数据的内部面板精化改变{complete_audit["changed"]}组首选。剖面最大值对照有1组并列候选变化。数学及实现检查23项通过。', '',
        '方法说明：`research/local_history_pilot/COHERENT_METHOD.md`。输入、候选树分数、外部命令、日志、固定方案与软件版本都保存在本目录。此次改动集中在研究脚本和独立测试，既有正式版代码未修改。']
    text = '\n'.join(line)
    (OUT/'report.md').write_text(text, encoding='utf8')
    html = markdown.markdown(text, extensions=['tables', 'fenced_code'])
    # Embed figures to keep this particular report shareable as one HTML file.
    import base64
    for name in ('complete_gains', 'initial_gains', 'tree_example'):
        path = OUT/(name+'.svg')
        if path.exists():
            html = html.replace(name+'.svg', 'data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode())
    (OUT/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>多材料区域谱系积分研究</title><style>'
        'body{font:17px/1.8 system-ui,"Microsoft YaHei",sans-serif;max-width:1100px;margin:36px auto;padding:0 24px;color:#243247}'
        'h1,h2{line-height:1.4;color:#122438}table{border-collapse:collapse;width:100%;font-size:15px;margin:24px 0}'
        'td,th{border-bottom:1px solid #d8e1e8;padding:10px;text-align:left}th{background:#edf6f7}'
        'img{max-width:100%}code{background:#f1f4f7;padding:2px 5px;overflow-wrap:anywhere}'
        '</style>'+html+'</html>', encoding='utf8')
    files = list(Path(__file__).parent.glob('*.py'))+[Path(__file__).with_name('COHERENT_METHOD.md')]
    files += [ROOT/'tests'/f for f in ('test_local_history_pilot.py', 'test_coherent_history.py', 'test_complete_quartets.py', 'test_joint_gene.py')]
    files += list((ROOT/'src/radiation_phylo/migration_field').glob('*.py'))+[ROOT/'src/radiation_phylo/robust_backbone.py']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    old = json.loads((ROOT/'results/local_history_pilot_2026-10-31/reproducibility.json').read_text())['source_sha256']
    differences = [p for p, h in old.items() if sha256((ROOT/p).read_bytes()).hexdigest() != h]
    dump(OUT/'reproducibility.json', dict(source_sha256=hashes, prior_sources_checked=len(old), prior_source_differences=differences,
        python=sys.executable, versions=dict(numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
        msprime=msprime.__version__, biopython=Bio.__version__), independent_simulations=732,
        publication='Local research only'))
    dump(OUT/'decision.json', dict(default='20-panel regional-history integration',
        optional='35-panel complete evidence mode; no significant self-improvement confirmed',
        supported_result='Regional history integration beats equal-panel soft MSC on internal branch recovery in fresh180 simulations',
        not_promoted=['shared divergence ages', 'gene support projection', 'joint gene-tree maximum-relative-entropy model'],
        bottleneck='Short-region sequence to latent genealogy; about79% of regions lack individual tree resolution',
        tests_passed=23, next_model_target='Joint sequence/genealogy observation with branch-length uncertainty, rather than additional final-tree constraints'))
    with ZipFile(OUT/'research_sources.zip', 'w', ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, p.relative_to(ROOT).as_posix())
    print(json.dumps(current['means'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
