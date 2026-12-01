"""Self-contained local research report and exportable scientific figures."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from study import dump
OUT=ROOT/'results/local_history_pilot_2026-10-31'


def percent(x):return f'{100*x:.1f}%'


def main():
    d=json.loads((OUT/'analysis.json').read_text(encoding='utf8'))
    main=d['confirmation'];o=main['overall'];p=d['profile_controls']
    metrics=[('IQ-TREE concat',o['paired']['IQTREE_concat']),
        ('IQ-TREE + ASTRAL (collapsed)',o['paired']['IQTREE_ASTRAL_collapsed']),
        ('CASTER',o['paired']['CASTER']),('Exhaustive concat ML',p['paired']['exhaustive_concat_ML']),
        ('Soft locus vote',p['paired']['profile_soft_vote']),('Soft MSC control',p['paired']['profile_soft_MSC'])]
    fig,ax=plt.subplots(figsize=(8.8,4.6))
    for i,(name,r) in enumerate(metrics):
        value=100*r['mean_difference'];lo,hi=np.array(r['ci95'])*100
        ax.errorbar(value,len(metrics)-1-i,xerr=[[value-lo],[hi-value]],fmt='o',color='#087f8c',capsize=4)
    ax.axvline(0,color='#667085',ls='--',lw=1)
    ax.set_yticks(np.arange(len(metrics)),[m[0] for m in metrics][::-1])
    ax.set_xlabel('Local relationship accuracy gain (percentage points; paired 95% interval)')
    ax.set_title('720 independent simulations; positive values favor the local-history prototype')
    ax.grid(axis='x',alpha=.18);fig.tight_layout()
    fig.savefig(OUT/'paired_gains.svg');fig.savefig(OUT/'paired_gains.png',dpi=180);plt.close(fig)

    lines=['# 局部历史路线：改进、确认与弱点定位','',
        '**结论：整段谱系积分对常见硬建树流程有小幅、可重复的关系恢复收益；对更强的软支持对照，主确认试验优势尚未显著。单独扩大或共享祖先尺度没有带来独立的正确率增量。下一步应检验全局分化时间与祖先节点的一致约束，暂缓增加网络复杂度。**','',
        '本轮未分析瓦苇。实证主案例为公开Heliconius蝴蝶多区域DNA；算法性能用有真值的独立模拟检验。现有正式版和发布包保持不变，未对外发布。','',
        '## 1. 这次实际改变了什么','',
        '从“预测另一来源的DNA”改为直接判断三个材料中谁与谁更近，并使用一个明确外群。每个独立区域有自己的潜在基因树；全部可能关系及其共祖时间保留到整段序列似然中。分化间隔、祖先尺度和突变尺度未知，均从固定候选族中积分。区域间速率差异作为交流以外的竞争解释。','',
        '随机积分在真实数据上出现不稳定，因而实现了全部有序共祖路径的确定性正权求积。随后增加祖先群体大小不同的模型扩展，以及真实谱系转移的机制检查。','',
        '## 2. 720组独立确认：关系是否判断得更好','',
        '六类条件各120组：极短分化、部分可辨分化、交流、缺失、少数长区域、区域速率差异。人口参数由连续区间随机生成；拟合不读取真实参数、类别标签或历史分组。','',
        '| 方法 | 正确率 | 原型相对该方法的增量 | 配对95%区间 |',
        '|---|---:|---:|---:|']
    lines.append(f'| 局部历史积分原型 | {percent(o["new_accuracy"])} | — | — |')
    for name,key in [('拼接IQ-TREE（JC，fast）','IQTREE_concat'),('IQ-TREE → ASTRAL（折叠无信息分支）','IQTREE_ASTRAL_collapsed'),('CASTER-site','CASTER')]:
        r=o['paired'][key];lo,hi=np.array(r['ci95'])*100
        lines.append(f'| {name} | {percent(o["external_accuracy"][key])} | +{100*r["mean_difference"]:.2f}个百分点 | {lo:.2f}至{hi:.2f} |')
    for name,key in [('穷举三关系的拼接ML','exhaustive_concat_ML'),('区域软支持平均','profile_soft_vote'),('区域软MSC对照','profile_soft_MSC')]:
        r=p['paired'][key];lo,hi=np.array(r['ci95'])*100
        lines.append(f'| {name} | {percent(p["accuracy"][key])} | +{100*r["mean_difference"]:.2f}个百分点 | {lo:.2f}至{hi:.2f} |')
    lines+=['','普通流程的部分损失来自把很弱的区域信号硬选成一棵树。穷举并保留软支持即可拿回一批信息。原型比软MSC对照高约1.7个百分点，区间跨零；因此不能把对硬流程的全部收益归为新增模型贡献。','',
        '![配对收益](paired_gains.svg)','',
        '所有区间按完整独立模拟重采样，六类条件分层。外部程序720组全部完成。IQ-TREE采用明确记录的fast流程；穷举ML对照补查三种关系的搜索问题。比较范围为本轮局部模型与这些具体流程。','',
        '| 条件 | 原型 | 拼接IQ-TREE | 修正ASTRAL | CASTER |',
        '|---|---:|---:|---:|---:|']
    names=dict(rapid='极短分化',moderate='部分可辨分化',pulse='含交流',missing='缺失',few_long='少数长区域',rate_heterogeneity='区域速率不同')
    for r in main['scenarios']:
        lines.append('| '+ ' | '.join([names[r['scenario']],percent(r['new_accuracy'])]+[percent(r['external_accuracy'][m]) for m in ['IQTREE_concat','IQTREE_ASTRAL_collapsed','CASTER']])+' |')
    audit=main['deterministic_audit']
    lines+=['',f'前360组又用确定性5阶积分复核：{audit["changed_best"]}组首选关系发生改变，汇总收益保留。极短分化与交流条件依然接近随机；本轮收益集中在可以部分分辨的条件。','',
        '## 3. 常规模型失配','',
        '额外180个全新模拟，三类条件各60组。HKY条件的外部IQ-TREE使用HKY模型；原型仍使用JC观测。','',
        '| 条件 | 原型 | 拼接IQ-TREE | 修正ASTRAL | CASTER |',
        '|---|---:|---:|---:|---:|']
    stress_names=dict(ancestral_Ne='祖先群体大小不同',within_region_recombination='区域内存在重组',HKY_composition='HKY与碱基组成不均匀')
    for r in d['stress']['summary']:
        lines.append('| '+' | '.join([stress_names[r['scenario']],percent(r['accuracy']['rate_linked_MSC'])]+[percent(r['external_accuracy'][m]) for m in ['IQTREE_concat','IQTREE_ASTRAL_collapsed','CASTER']])+' |')
    lines+=['','人口大小不同是已定位的模型弱点：主模型没有优于简单距离和修正ASTRAL。针对这个弱点，扩展允许两个祖先阶段有不同共祖率，并对固定比例族积分。','']
    ancestral=json.loads((OUT/'ancestral_extension/summary.json').read_text())['cases']
    for phase,label,old in [('stress','60组祖先大小不同的数据',.8166666666666667),('confirmation','60组共同祖先大小的对照',.8)]:
        group=[r for r in ancestral if r['phase']==phase];new=np.mean([r['scores']['ancestral_MSC']['correct'] for r in group])
        lines.append(f'- {label}：{percent(old)} → {percent(new)}。')
    lines+=['','这是定位后的探索性改动，下一轮需用新模拟确认。它提供了有机理含义的修改方向，但目前提升幅度有限。','',
        '## 4. 网状历史：目前走到了哪里','',
        '两种物种历史的简单混合在720组确认中没有改善首选关系。又增加192组机制试验，对人口模型显式加入一次谱系转移，比较纯树与交流解释。','',
        '| 设置 | 检出交流/总数 | 纯树推断原生关系 | 启用交流选择后的原生关系 |',
        '|---|---:|---:|---:|']
    if 'ancestral_confirmation' in d:
        fresh=d['ancestral_confirmation']
        insert=lines.index('这是定位后的探索性改动，下一轮需用新模拟确认。它提供了有机理含义的修改方向，但目前提升幅度有限。')
        extra=['上述探索完成后，冻结五个祖先比例及先验，新增240组独立模拟确认；两类条件各120组。','',
               '| 新模拟条件 | 祖先大小扩展 | 共同祖先大小模型 | 软MSC对照 |','|---|---:|---:|---:|']
        for row in fresh['by_scenario']:
            b=row['baselines']
            extra.append(f'| {row["scenario"]} | {percent(row["new_accuracy"])} | {percent(b["constant_ancestor"])} | {percent(b["profile_soft_MSC"]) if "profile_soft_MSC" in b else "待计算"} |')
        extra+=['','新模拟的配对差值：']
        for key,label in [('constant_ancestor','共同祖先大小模型'),('profile_soft_MSC','软MSC对照')]:
            if key in fresh['paired']:
                r=fresh['paired'][key];lo,hi=np.array(r['ci95'])*100
                extra.append(f'- 相对{label}：{100*r["mean_difference"]:+.2f}个百分点，95%区间{lo:.2f}至{hi:.2f}。')
        lines[insert:insert+1]=extra
    for r in d['pulse']:
        lines.append(f'| {r["name"]} | {r["pulse_selected"]}/{r["n"]} | {percent(r["accuracy"]["pure"])} | {percent(r["accuracy"]["selected"])} |')
    lines+=['','较有信息的交流设置也只检出8/48，纯树对照误选4/48，原生关系恢复没有提高。当前网络模块不值得作为正式贡献扩展。交流检测、原生骨架识别和方向判断需要分别验收。','',
        '## 5. 公开蝴蝶数据','',
        '从已核验Dryad归档中固定抽取210个基因，每个取连续500列，覆盖21条染色体，7份材料。比较20个三内群组合，Etal作外群。按染色体奇偶留出，基因不作为独立染色体重复。','',
        '普通GTR拼接树、GTR基因树→ASTRAL和CASTER的主要骨架一致：Hdem–Hsar、HeraRef–Hhim较稳定，Hhsa和Htel靠近后者。当前原型没有凭这些数据确立一个新的全局历史。','',
        '积分复核使早期的许多混合信号消失。到9阶仍保留两个名义上超过两倍标准误的局部候选：Hdem–HeraRef–Htel，以及Hdem–Hhim–Htel；相对纯树的每留出染色体平均对数收益分别约0.09和0.28。候选来自20次局部比较，效应较小；它们作为机制排查对象保留。','',
        '祖先大小扩展对这两个候选的结果另存于ancestral_extension/public；低阶结果与高阶结果分别保留，数值变化不能计为生物学证据。','',
        '## 6. 下一步的投入顺序','',
        '1. 以区域软MSC为必须超过的对照；保留直接关系恢复作为主指标，不再靠硬建树对照获得主要优势。',
        '2. 停止孤立扩大祖先参数网格。下一项实质模型假设是让重叠局部关系共享具体分化时间与祖先节点，而非仅共享一个尺度类别。',
        '3. 将积分误差进入模型选择条件；差值未超过数值变化时保持未解析。',
        '4. 交流模块先提高已知模拟中的检出和错误控制，再扩大真实网络解释。',
        '5. 继续暂缓公开与正式版命名。当前对常见流程有小幅收益，超过更强软证据方法的证据还需要补齐。','',
        '完整数值见analysis.json；输入、随机种子、外部命令和负结果保留在同目录。方法说明位于research/local_history_pilot/METHOD.md。']
    if 'shared' in d:
        insert=lines.index('## 6. 下一步的投入顺序')
        extra=['## 6. 多局部共享的探索','',
            '另做六个内群加一个外群的模拟。每组比较全部945棵候选树，组合20个局部关系；分别采用共同祖先尺度、各局部独立尺度、各局部共享尺度。重叠信息使用固定1/20温度的复合分数，只评价点关系恢复。','',
            '| 条件 | 数据组数 | 共同尺度：分支正确率 | 独立尺度 | 共享尺度 |','|---|---:|---:|---:|---:|']
        for r in d['shared']['summary']:
            extra.append('| '+' | '.join([r['name'],str(r['n'])]+[percent(r['metrics'][m]['branch_accuracy']) for m in ('constant_ancestor','independent_ancestor','shared_ancestor')])+' |')
        extra+=['','这项探索没有显示共享尺度带来的额外分支恢复收益。当前局部人口几何仍然各自变化，共享一个尺度类别对关系排序的约束太弱；共享具体历史节点和分化时间是另一项尚待测试的模型。','']
        lines[insert:insert]=extra
        lines[lines.index('## 6. 下一步的投入顺序')]='## 7. 下一步的投入顺序'
    text='\n'.join(lines)+'\n';(OUT/'report.md').write_text(text,encoding='utf8')
    svg=(OUT/'paired_gains.svg').read_text(encoding='utf8')
    html=markdown.markdown(text,extensions=['tables','fenced_code'])
    html=html.replace('<img alt="配对收益" src="paired_gains.svg" />',svg)
    (OUT/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部历史路线研究</title><style>body{font:17px/1.8 "Microsoft YaHei",sans-serif;max-width:1080px;margin:42px auto;padding:0 28px;color:#182230}h1,h2{line-height:1.35}h2{margin-top:38px}table{border-collapse:collapse;width:100%;font-size:15px}th,td{border-bottom:1px solid #d0d5dd;padding:9px;text-align:left}th{background:#eef6f7}svg{max-width:100%;height:auto}strong{color:#075b64}</style>'+html+'</html>',encoding='utf8')
    print(str(OUT/'report.html'))


if __name__=='__main__':main()
