# PHYLOFT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24742273.svg)](https://doi.org/10.5281/zenodo.24742273)

**PHYlogenetic Links, Overlapping Features and Trees**

发现系统发生联系、重叠特征与关系树。

PHYLOFT起源于对**瓦苇属（Haworthia）分类与演化问题**的研究。瓦苇的遗传分化浅、自然杂交广泛，不同居群可能呈现不同的遗传联系。为研究这些问题，我们开发了保留具体材料证据、在拟合后核验现有分类的框架，也希望它能用于其他复杂类群。

软件保留三种互补的方法：

- **ROEF**：发现每种DNA来源中的样本联系和可重叠的特征组，列出支持它们的碱基，并检查缺失数据会不会改变归属。
- **自适应区域谱系积分**：根据多个遗传区域构建全局关系树，对局部谱系的不确定性进行积分，并补充有助于区分竞争树的四样本比较。
- **精细历史推断（完整似然框架）**：针对少量末端单元，比较没有交流和发生过一次交流的历史模型，对祖先谱系的合并路径和各来源谱系进行积分，拟合候选历史及其参数。实现接受4—6个单元，比较验证覆盖5个，计算量明显高于骨架推断。

ROEF和骨架推断共用报告页面，可以一起查看联系、来源树、诊断位置和现有名称；精细历史推断单独运行，输出候选历史结果和专门报告。材料是观测，已知居群用于控制重复采样，物种和变种名称在拟合后用于核验与汇总。

[English](README.md) · [输入格式](docs/INPUTS.md) · [方法与结果](docs/METHODS.md) · [测试与复现](docs/REPRODUCIBILITY.md)

## 方法贡献

- **根据竞争树补充证据。** 自适应区域谱系积分保留每个遗传区域内共享的谱系结构，选择能区分候选树的四样本比较，并在树搜索中用精确增量评分复用没有改变的部分。已冻结的模拟比较支持其在所测条件下提高建树准确率，运行时间高于强化版ASTRAL。
- **可重叠、可核查的多信号分类证据。** ROEF在各DNA来源内联合编码SNP、去噪的简单插入/缺失（SIC）与IUPAC杂合双峰精确边缘概率，保留具体样本联系与重叠诊断单元；用精确分数区间判断缺失位点是否改变归属，结合整块留出与双比对筛选稳健局部结构，并在拟合后提供双源凭证质检与带反近祖矛盾守卫的开集三态判别。
- **明确比较局部历史假说。** 完整似然框架对祖先谱系的合并路径和各来源谱系进行积分，比较分支与交流历史，并保留候选历史及拟合参数供核查。现有验证覆盖少量研究单元，网络恢复能力和计算成本仍是主要限制。

这些贡献体现在模型结构、证据选择、计算方法与分类流程的结合上。[方法与结果](docs/METHODS.md)说明各模块采用的方法、比较设置和验证结果。

## 运行示例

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
| 比对FASTA中哪些样本共享SNP、杂合双峰与2bp以上内部插缺特征？ | `phyloft roef --multisignal-fasta` | 多信号ROEF图谱（`atlas.json`），含杂合桥接与结构插缺证据 |
| 成百上千个独立基因座中存在哪些重叠因子与跨物种交流热点？ | `phyloft multilocus` | 主干因子、次级重叠因子与四象限不对称检验热点 |
| 无标签拟合后哪些凭证存在核质分流、双源错鉴或单源异种嵌入？ | `phyloft audit` | 拟合后数据库质检清单（`audit.json`） |
| 多个独立遗传区域支持怎样的全局树？ | `phyloft backbone` | Newick树文件、竞争树和局部证据 |
| 少量研究单元支持怎样的分支与交流历史？ | `phyloft history` | 候选历史、拟合参数、骨架树和专门报告 |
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

## 结果展示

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

在ROEF多信号拼盘模拟基准（36组含内部插缺、杂合位点与32%缺失的快速辐射）中，完整ROEF的留出居群识别准确率为**45.69%**，显著优于JC69邻接树（33.51%）、p-distance（37.03%）及公平SNP-only对照（$r=0$，39.94%；均$p=5.0\times 10^{-5}$），数值略高于纯DNA的IQ-TREE 2（42.36%），并与输入相同去噪SIC分区的IQ-TREE 2打平（45.95%，$p=0.891$）。在开集三态判别（未知纯种、F1杂交、深层外群）中，默认$\ln(9)$矛盾守卫将F1杂交误判为纯种压降至24.31%（距离阈值基线为85.42%–100.0%，$p=5.0\times 10^{-5}$），检出58.33%杂交种（基线为0%），汇总纯种精确率（Pure-Call PPV）达71.28%（单数据集配对对比分区IQ-TREE 2 + SIC为$p=0.038$；调严至$\ln(4)$后外群拒识升至74.31%、PPV达74.71%），三态均值达65.28%。在24组端到端双源凭证扰动基准（960份凭证从头重拟合）中，`phyloft audit`达到100.0% PPV（34/34；双源检出70.83%、总预警87.50%、对照0/864误报、叶绿体捕获0%误升级），并在狭义瓦苇大类（$n=419$）与东南亚兜兰*Paphiopedilum* sect. *Barbata*（$n=160$）两个独立植物类群上得到验证。

[方法说明](docs/METHODS.md)介绍假设、比较设置和高级模型；`benchmarks/`保存冻结结果与脚本，[复现指南](docs/REPRODUCIBILITY.md)说明哪些实验可以直接重跑。

## 精细历史推断与跨来源预测

完整似然框架就是前面列出的第三种方法，适合围绕明确的生物学问题，对少量单元进行深入分析。它的输入格式和计算设置与骨架方法不同，输出 `result.json`、`scaffold.nwk` 和 `report.html`。共用的 `analyze` 命令运行ROEF和骨架推断；精细历史分析需要明确调用：

```sh
phyloft history --help
```

该入口沿用计算结束后写入结果的方式，尚无逐阶段恢复功能。[方法说明](docs/METHODS.md#complete-likelihood-history)介绍模型与验证结果，[输入指南](docs/INPUTS.md#advanced-formats)介绍资料要求。

软件还保留 `phyloft predict`，用于ROEF-DR跨来源序列预测。这个预测模型有自己的配对训练资料要求，详见方法和输入指南。

## 开发与测试

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python benchmarks/reproduce_frozen_case.py --out outputs/regression
```

修改代码或报告问题前，可先读[贡献说明](CONTRIBUTING.md)。发布检查包括安装、数值回归、恢复运行和报告交互。计算内核已经冻结，新的模型效果需要通过新的比较验证。

## 作者、许可证与引用

作者：**雨筠YujunCC**（[ORCID: 0009-0005-1741-7931](https://orcid.org/0009-0005-1741-7931)）。代码使用[BSD-3-Clause许可证](LICENSE)，允许学术和商业使用、修改及再分发，要求保留版权声明，禁止借作者名义为衍生产品背书。

引用软件时，可使用[CITATION.cff](CITATION.cff)、GitHub页面的“Cite this repository”，或直接引用Zenodo总DOI（[`10.5281/zenodo.24742273`](https://doi.org/10.5281/zenodo.24742273)，涵盖全部归档版本），并写明实际使用的版本号（如`v0.18.2`）。
