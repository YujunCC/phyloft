# PHYLOFT

**PHYlogenetic Links, Overlapping Features and Trees**

发现系统发生联系、重叠特征与关系树。名字中间的 **LOF** 也藏着 *Loom of Fate*（命运的织机），是一个《原神》彩蛋。

PHYLOFT帮助研究者检查复杂类群的亲缘关系和分类边界，在一个Python包中提供两种主要方法：

- **ROEF**：发现每种DNA来源中的样本联系和可重叠的特征组，列出支持它们的碱基，并检查缺失数据会不会改变归属。
- **自适应区域谱系积分**：根据多个遗传区域构建全局关系树，对局部谱系的不确定性进行积分，并补充有助于区分竞争树的四样本比较。

两种方法使用同一套输入约定，可以在同一页面中查看联系、来源树、诊断位置和现有名称。材料是观测，已知居群用于控制重复采样，物种和变种名称在拟合后用于核验与汇总。

[English](README.md) · [输入格式](docs/INPUTS.md) · [方法与结果](docs/METHODS.md) · [测试与复现](docs/REPRODUCIBILITY.md)

## 先看一个例子

下载源码包或克隆仓库后，用浏览器打开 `examples/demo_report.html`。这是包含两种DNA来源的人工示例，可离线使用。点击样本或连线可以查看证据；勾选“显示待确认联系”，可以看到尚未通过重拟合重复性要求的候选线。

使用Python 3.11或3.12，在仓库目录创建环境：

```sh
python -m venv .venv
```

PowerShell中用 `.venv\Scripts\Activate.ps1` 激活，Linux/macOS中用 `source .venv/bin/activate` 激活，然后安装并运行：

```sh
python -m pip install .
phyloft --version
phyloft analyze --data examples/paired_sources.npz --metadata examples/metadata.json --out outputs/demo --tree-mode per-source --replicates 12 --search-mode nni
```

完成后打开 `outputs/demo/report.html`。这条命令使用12次重拟合，方便快速体验；默认设置为64次。随包报告使用64次重拟合和较小的树搜索预算，设置记录在 `examples/demo_protocol.json` 中。

软件使用CPU，默认一个数值线程，运行时无需外部建树程序或原研究目录。发布验证实际使用的依赖版本列在 `requirements-verified.txt` 中。

## 按问题选择命令

| 想解决的问题 | 命令 | 主要输出 |
| --- | --- | --- |
| 哪些样本共享有区分力的DNA特征？ | `phyloft roef` | 样本联系、重叠特征组和缺失证据范围 |
| 多个独立遗传区域支持怎样的全局树？ | `phyloft backbone` | Newick树文件、竞争树和局部证据 |
| 联系和来源树与现有分类有什么关系？ | `phyloft analyze` | 单文件交互报告 |
| 新材料与已有参考样本有什么联系？ | `phyloft query` | 参考分数和权重 |

每个命令加 `--help` 查看参数。原有的 `radiation-phylo`、`radiation-roef`、`radiation-backbone` 命令继续可用；Python导入名保留为 `radiation_phylo`，兼容已有脚本。

## 使用自己的序列

每种DNA来源准备一个已经比对好的FASTA文件。不同文件用相同ID对应同一份材料，允许材料缺少某个来源。相互连锁的叶绿体片段应合成一个来源。

```sh
phyloft prepare --fasta cp=examples/cp.fasta --fasta ITS=examples/ITS.fasta --metadata examples/metadata.json --out outputs/input.npz
phyloft analyze --data outputs/input.npz --metadata outputs/input.metadata.json --out outputs/my_study --tree-mode per-source
```

把示例路径换成自己的文件即可。材料信息文件记录名称、凭证和已知居群。名称用于结果展示与核验；全局树遇到同居群多份材料时，需要明确使用 `--representatives best-covered`，选择覆盖最完整的材料作为代表，结果会记录选中了哪些材料。

多个独立区域可以用“区域 × 材料 × 位置”的数值数组输入：

```sh
phyloft backbone --data examples/independent_regions.npz --out outputs/backbone
```

[输入指南](docs/INPUTS.md)介绍数组编码、连锁片段分组、材料信息和新样本查询。

## 怎样看结果

联系图的连线接到具体样本，可以按DNA来源筛选。图上距离用于排版。“可重复”表示联系在指定的整块留出重拟合中反复出现；“未分辨集合”记录现有观测还分不开的材料。

特征组允许重叠，每组列出诊断碱基，以及缺失位置可能造成的分数范围。关系树展示分支结构，本版没有估计枝长和年代。现有名称与计算结果放在一起，方便检查同名材料内部的差异，或不同名称之间的共同特征。

主要结果保存在 `report.html`、`result.json`、`protocol.json`、`roef/atlas.json` 和各来源的 `backbone.nwk` 中。运行记录包含输入校验值和参数。使用相同命令与输出目录重跑，会复用已完成的来源拟合、四材料积分和搜索阶段；中断的单个来源拟合或搜索阶段会重新计算。更换输入或参数时，使用新的输出目录。

## 方法与已有结果

ROEF结合了按居群平衡的参考评分、少量诊断位点定义的特征组、缺失碱基的精确分数范围，以及整块留出检查。每种DNA来源分别拟合，默认用来源中全部可用变异位置计算参考分数，再用少量位置解释特征组。

区域谱系积分在每个遗传区域内对共享谱系进行积分，用四样本证据为全局树评分，并补充能区分竞争树的比较。树发生局部变化时，增量评分复用没有改变的部分。基准实验使用实测外群、成对模型起点和NNI/SPR搜索，下面是对应的示例入口：

```sh
phyloft backbone --data examples/frozen_seven_tip.npz --outgroup U6 --pair-start --out outputs/frozen
```

已冻结的36组模拟建树比较中，平均内部分支F1为 **0.6769**，固定比较面板为0.6469，强化版ASTRAL为0.6224，CASTER-site为0.5450，拼接IQ-TREE为0.6399。F1衡量恢复出的内部分支与真实分支的一致程度。实验覆盖7、12、24个居群，每组48个区域、每区域250个碱基，采用JC69碱基替换模型，未加入基因交流。总运行时间中位数为66.8秒，强化版ASTRAL为10.9秒。

ROEF另一个新居群检索实验中，完整参考证据达到86.1%，旧参考模型对照为86.8%。当前图谱增加了可核查的样本联系、特征组和缺失数据处理。实验性的32位点查询没有确立准确率改善，因此没有作为默认入口。

[方法说明](docs/METHODS.md)介绍假设、比较设置和高级模型；`benchmarks/`保存冻结结果与脚本，[复现指南](docs/REPRODUCIBILITY.md)说明哪些实验可以直接重跑。

## 高级分析

`phyloft history`用于计算量较大的零次或一次交流历史模型；`phyloft predict`用于ROEF-DR跨来源序列预测。历史模型实现接受4—6个末端单元，比较验证覆盖5个。两者有各自的输入要求，详见方法和输入指南。

## 开发与测试

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python benchmarks/reproduce_frozen_case.py --out outputs/regression
```

修改代码或报告问题前，可先读[贡献说明](CONTRIBUTING.md)。发布检查包括安装、数值回归、恢复运行和报告交互。计算内核已经冻结，新的模型效果需要通过新的比较验证。

## 作者、许可证与引用

作者：**雨筠YujunCC**。代码使用[BSD-3-Clause许可证](LICENSE)，允许学术和商业使用、修改及再分发，要求保留版权声明，禁止借作者名义为衍生产品背书。

引用软件时，可使用[CITATION.cff](CITATION.cff)或GitHub页面的“Cite this repository”，并写明实际使用的版本。目前尚无对应论文，软件引用用于标明分析采用的实现。
