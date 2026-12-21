# 细胞记录、连接组与 XOR 项目研究方向

内部研究备忘录 · 2026-12-21

## 建议先验证的问题

**改变输入 B 时，输入 A 对细胞或回路输出的效应会变吗？候选整合规则能否预测未见输入组合下的细胞响应或回路错误？**

建议先在一个有干扰的情境决策任务上检验回路预测，同时查 Ding 2026 的同细胞刺激条件和重复试次。
MICrONS 回答另一个问题，即知道哪些输入细胞确实连到目标细胞，能否改善样本外预测。

[已查证] 现有人工宿主中，Bilinear 的 20/20 个条件恢复乘法，SwiGLU 的 20/20 个条件恢复 SwiGLU 类函数。Seq-MNIST 即使在成功运行中达到 98.44% 的平均准确率，单个 InnerNet 的响应面仍无法稳定识别为标准门控。后续需要用新条件下的行为检验候选公式。 [项目结果](../RESULTS_CN.md) · [宿主审计数据](../results/audit/causal_matrix_summary.json)

### 小型 RNN：先锁定预测，再做算子替换

1. 先做一项带干扰的证据积累或情境决策任务。保留两路可控信号，用提示指定任务相关通道。比较允许输出非线性的灵活加性模型、固定门控或乘法，以及二输入 InnerNet。按相同种子配对，匹配训练预算和参数量，并检查各组在常规条件下的表现是否可比。
2. 只用常规输入和拟合分区提炼简单公式。冻结外围网络和读出，在同一个宿主逐个替换算子。查看测试结果前锁定各公式对错误方向、错误率随干扰强度变化的预测，以及区分它们的输入组合。
3. 留出完整的输入组合，并额外扫过训练范围之外的干扰强度。检查替换后的回路是否按预测变化，以及简式在常规条件下是否保留原本行为。先看跨种子能否复现，再考虑在第二个任务上做同一项验证。开始训练时，从 Mind Cluster 的少量 Slurm 作业实测训练和分析耗时，再估整批预算。

### Ding 2026：先核对同一细胞看到的条件

- [已查证] 仓库 SQL 含 `fixed_part`、`variable_part`、`fixed_swap`、`variable_swap` 及对应原图条件。扩展图 6 一次遮挡或替换一个视觉子区。两个子区由图像定义，实验输出是目标细胞的钙响应。 [扩展图 6](https://www.nature.com/articles/s41593-026-02213-3#Fig12) · [条件字段](https://gin.g-node.org/cajal/microns-vei-2025/src/master/source_data)
- 先核查同一细胞、同一刺激族的实际图像、mask、空白、单侧和联合条件，以及每条件重复数。完整的「空白、A、B、A+B」交叉与多档强度网格尚未核实。现有遮挡和替换可用于有限的视觉特征交互分析，范围取决于实际覆盖和质控。
- 条件有足够重叠时，将同一原图的各个版本放进同一分区，比较灵活加性、除法归一化和二元模型对留出刺激响应的预测。两种特征如果总随同一幅图一起变化，交互效应难以与刺激差异分离。结论限定在这些视觉输入及测得的胞体响应。

### MICrONS mm³：解剖连接有没有额外预测价值

- 先选一个有功能与电镜配准的扫描，用固定 CAVE 数据版本统计候选 `pre₁, pre₂ → post`，即两条已查到的突触边会聚到同一个目标细胞。三者须有高置信配准、扫描内时间重叠和可用的活动轨迹。去掉重复 ROI，并按成像平面核对实际采样时间。同一天的不同扫描缺少所需的同步时间轴。三元组数量与分支标签覆盖仍待查。 [同细胞查询教程](https://github.com/cajal/microns_phase3_nda/blob/v8/tutorial_notebooks/Matched_Cell_Functional_Data.ipynb)
- 在留出的刺激段上比较只含刺激与行为的模型、加上两路各自效应的灵活加性模型、以及允许两路交互的模型。用距离、视觉调谐等匹配的非连接或重排边作对照，并在可行时留出目标细胞复核。相同画面、瞳孔和跑动可以共同驱动两路活动，应进入对照分析。
- 该功能连接组来自一只小鼠，活动记录主要覆盖兴奋性细胞。胞体钙信号反映经过时间滤波的活动，突触位置提供结构约束。可检验的结论是连接约束下的样本外预测；具体输入通路的整合函数需要独立干预和同细胞记录。 [MICrONS 资源论文](https://doi.org/10.1038/s41586-025-08790-w)

### 继续条件

- **继续计算线**：候选公式对留出条件作出不同预测，同宿主替换后测得对应错误模式，并能跨种子复现。若差异只出现在拟合分数或总体准确率，先保留为模型表现结果。
- **继续视觉或连接组分析**：同细胞组合和重复数足以估计响应，或同扫三元组与匹配对照有足够覆盖。交互模型在留出条件上的增益超过灵活加性基线，并能跨细胞复核。若刺激与行为解释了增益，或组合及同步覆盖不足，现有数据无法判断细胞整合机制。Soft XOR 只作为待比较的一类响应面。

## Andreas 相关数据目录

以下状态依据论文的 Data Availability、官方仓库清单或公开接口。出现「清单」的是资产或字段层面的核查，只有注明匿名检查的条目做了文件端点抽查。

EM 指电子显微镜成像，ROI 指从功能影像分割出的细胞区域。CAVE 提供可按版本查询的配准和突触表。

### 公开文件与注册查询

| 数据 | 开放范围与用途 |
| --- | --- |
| **MICrONS mm³，Nature 2025** | DANDI `000402` 固定版 `0.230307.2132` 列出 19 个 CC BY 4.0 的 NWB 文件。匿名读取单个文件的 8 字节返回 HTTP 206。公开 BossDB NDA v8 对象和表文档提供逐细胞荧光、反卷积活动、ROI 掩模、帧时间、刺激与行为。另有校正后双光子 TIFF，未核实预处理前成像。突触和 `coregistration_manual_v4` 可通过注册后的 CAVE 查询。v1300 的人工配准含 19,181 个 ROI、15,439 个 EM 神经元。适合查结构、活动与同步覆盖。 [DANDI](https://dandiarchive.org/dandiset/000402/0.230307.2132) · [NDA v8](https://github.com/cajal/microns_phase3_nda/tree/v8) · [官方数据页](https://www.microns-explorer.org/cortical-mm3#f-data) |
| **MICrONS Phase 1，Cell 2022** | 另一只小鼠的 V1 L2/3 小体积数据。Zenodo 的 CC BY 4.0 清单含处理后的钙事件、刺激、结构双光子栈、双光子与 EM 配准点及突触表。官网列出约 90 GB 原始功能成像电影可按请求获取，同步行为未核实。可先了解细胞与突触表的对应关系。 [论文](https://doi.org/10.1016/j.cell.2022.01.023) · [官方页](https://www.microns-explorer.org/phase1) · [Zenodo](https://doi.org/10.5281/zenodo.5646567) |

### 公开文件，复用前联系作者

| 数据 | 开放范围与用途 |
| --- | --- |
| **Ding 2026，bipartite invariance** | GIN 清单含逐试次自然图像与处理后的钙响应、瞳孔、眼位和跑动。闭环数据含实际刺激、按图像 × 细胞 × 试次组织的响应、跨天匹配距离、响应相关性、人工剔除表及 MICrONS 子图。仓库标注 CC BY 4.0，README 同时要求新分析或发表联系作者并申请复用许可。完整原始双光子成像、Neuropixels spike times 与闭环逐试次行为状态的公开入口未确认。适合查同细胞视觉特征交互。 [正式论文](https://doi.org/10.1038/s41593-026-02213-3) · [GIN 数据 DOI](https://doi.org/10.12751/g-node.w7feq2) · [仓库说明](https://gin.g-node.org/cajal/microns-vei-2025) |
| **Franke & Willeke 2022，瞳孔与颜色选择性** | GIN 列出 50 个钙成像扫描。ImageNet 包含 UV/绿色视觉刺激、逐试次去卷积响应、重复图像 ID、试次顺序、瞳孔与跑动和扫描内 `unit_ids`。README 与 LICENSE 的复用表述有别。可分析视觉特征与状态的交互，药理扩瞳前后的同细胞配准宜另行询问。 [论文](https://doi.org/10.1038/s41586-022-05270-3) · [GIN 数据及条款](https://gin.g-node.org/cajal/Franke_Willeke_2022) |
| **Burg 2021 / Cadena 2019，猕猴 V1 spike counts** | 公开包有 7,250 张实际刺激、166 个 V1 单元的分箱 spike counts、最多四次重复，以及动物、session、unit ID 和缺失试次标记。Burg 用同一套数据研究除法归一化，可为 InnerNet 提供现成的除法归一化对照。README 要求发表新分析前联系作者。 [Burg 论文](https://doi.org/10.1371/journal.pcbi.1009028) · [数据 DOI](https://doi.org/10.12751/g-node.2e31e3) · [GIN 资产](https://gin.g-node.org/scadena/Cadena_PlosCB19_data) |
| **Dynamic Sensorium 2023/2024** | 公开竞赛包有逐鼠去卷积活动、动态刺激、瞳孔和跑动，测试响应留作盲评。GIN 标注 CC BY-NC-ND 4.0，同时要求新研究或发表前联系团队。适合训练视频响应对照。 [GIN 数据及条款](https://gin.g-node.org/pollytur/sensorium_2023_dataset) · [代码与基线](https://github.com/ecker-lab/sensorium_2023) |

Ding 正式论文中的数据 DOI 以 `w7feg2` 结尾，核查时返回 404。表中使用 DataCite 登记、实际可解析的 `w7feq2`。 [DataCite 登记](https://api.datacite.org/dois/10.12751/g-node.w7feq2)

### 公开子集或衍生材料

| 数据 | 开放范围与用途 |
| --- | --- |
| **Ding 2025，wiring rule** | BossDB 的 `node_data_v1.pkl` 和 `edge_data_v1.pkl` 提供扫描及单元 ID、试次平均实测响应、模型预测、连接边、突触数和轴突与树突邻近对照。逐试次分析需回到 mm³ 的功能表。适合先做节点与边的清点。 [文件说明](https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/functional_connectomics/node_and_edge_properties/v1/readme_v1.md) · [分析代码](https://github.com/cajal/microns-funconn-2025) · [论文](https://doi.org/10.1038/s41586-025-08840-3) |
| **Wang 2025，neural activity foundation model** | OmniMouse 来源表有 7 次标注来自论文的公开扫描，MICrONS 部分可另取。`fnn` 提供 MICrONS 数字孪生权重；论文全部 14 只小鼠的原始成像、逐细胞数据和逐鼠权重完整清单尚未找到。适合用已发布扫描做跨动物复核。 [数据可用性](https://www.nature.com/articles/s41586-025-08829-y#data-availability) · [扫描来源表](https://enigma-brain.github.io/omnimouse-data-release/dataset_details.html) · [模型](https://github.com/cajal/fnn) |
| **OmniMouse，ICLR 2026** | Hugging Face 为非 gated。清单有 253 个 `experiments` 和 7 个 `test_scans` 包，匿名抽查单个样本端点返回 200。包内为处理后的逐细胞活动、刺激和同步行为。CC BY 4.0 数据卡列有 12 只鼠的 68 次扫描暂缓发布。80M 权重清单公开。原始成像和全库 EM 配准未核实。适合跨动物和跨刺激检查模型。 [数据卡与文件](https://doi.org/10.57967/hf/8529) · [80M 权重](https://huggingface.co/the-enigma-project/omnimouse-80M) |

### 可索取的完整记录

| 数据 | 已确认的发布状态与索取内容 |
| --- | --- |
| **Walker 2019，Inception loops** | 正式版写明数据按请求提供，生成高驱动刺激 MEI 的代码公开。正式版有 5 只小鼠，每只选 150 个闭环目标。可索取该批次的实际刺激与对照图、跨天 cell ID 配准及逐重复响应。 [论文](https://doi.org/10.1038/s41593-019-0517-x) · [公开代码](https://github.com/cajal/inception_loop2019) |
| **Reimer 2014，皮层状态** | 未找到公开活动包。论文有清醒小鼠的 whole-cell 膜电位、靶向 VIP/SOM 记录和群体钙成像。可索取同步膜电位、细胞标记、瞳孔和运动时间轴，用于亚阈值及状态分析。 [论文全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4323337/) |
| **Ecker 2014，猕猴 V1 脑状态** | 旧数据库约 8.5 GB，文档含逐试次 spike times、LFP、光栅和清醒或麻醉标签。原下载地址抽查为 404，代码与引用该数据的教学记录仍有入口。可请作者提供完整数据库的新地址。 [论文](https://doi.org/10.1016/j.neuron.2014.02.006) · [数据库说明](https://github.com/aecker/ecker2014) · [教学记录](https://doi.org/10.5281/zenodo.4704658) |
| **Tolias 2007，猕猴同细胞跨天追踪** | 未找到公开活动或跨天匹配表。可询问 tetrode 波形或 spike times、逐试次刺激及跨天身份置信度，评估同一单元的长期稳定性。 [PubMed](https://pubmed.ncbi.nlm.nih.gov/17942615/) |

Segev 2016 是 Tolias 合著的历史对照。论文结合局部光遗传扰动与细胞记录，发表的验证主要使用单个刺激点。现有核查未发现配对输入同细胞记录的公开包。 [论文全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5136672/)

## 可以直接问 Andreas 的资料

1. 是否已有两路已识别的神经输入可独立改变、在同一目标细胞重复记录空白、A、B、A+B 的数据？若有，请同时问记录是胞体放电、膜电位还是树突活动，以及刺激时间和细胞配准是否可用。这是最直接的机制检验。若目前只有视觉子区刺激，可请提供 Ding 扩展图 6 的 1-2 个扫描导出，含实际图像和 mask、条件及试次 ID、逐次响应、跨天 cell ID、匹配质控及可用行为。
2. 是否有一个已对齐的 MICrONS 同扫小样本？请他推荐扫描与 CAVE 版本，所需字段是实际帧时间、活动、刺激和行为、ROI 与 EM 对照、校对后的突触边和已有树突分支标注。
3. 如果需要跨动物复核，可问 Wang 2025 的扫描与发布包对照清单，优先选择有重复刺激的数据。对需确认使用的资源，一并核对组内共享及发表衍生统计的条件。

## 合作讨论中推荐的论文与投稿信号

[已查证，合作讨论] 推荐者对 *Nature Machine Intelligence* 的发文量和影响力感兴趣，认为小任务有条件做大批重复，并建议读 Tolmachev 与 Engel 的工作。

[已查证，论文] Tolmachev 和 Engel 用模拟数据训练了 3 个任务 × 6 种 RNN 架构 × 每组合 100 个独立训练网络，共 1,800 个，每个 RNN 有 100 个单元。450 是其中一个决策任务的刺激条件数。论文报告训练步数，单次约 20 分钟的说法未核实。 [论文与 Methods](https://www.nature.com/articles/s42256-025-01127-2)

图 4 先从简化回路得到两个预测。ReLU 回路靠抑制压住无关通道，tanh 回路靠单元进入饱和区压住干扰。随后用训练范围外的强干扰在原网络里区分这两种机制。我们可以照这个顺序，先写下预测，再看替换算子后哪些输入组合下会犯错。 [图 4](https://www.nature.com/articles/s42256-025-01127-2/figures/4)

[推断] 小任务加机制检验符合这次讨论的取向，可把该刊列入投稿讨论。任务数、是否要真实神经数据以及首选期刊仍待团队商量。按官网 2025 年研究文章目录去重，有 135 篇 *Article* 和 3 篇 *Analysis*，这是单年发文量。 [期刊研究文章目录](https://www.nature.com/natmachintell/research-articles?year=2025)
