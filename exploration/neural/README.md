# 哪些记录能检验双输入整合？

2026-12-25。已取得 Steinmetz 单场的 4 个压缩片段，只含试次和被动刺激元信息。尚未解压核验数组或统计试次，未做神经放电分析。其他数据只核对公开资料，未联系作者。下文门槛是预实验设计，不代表实际覆盖。

| 数据 | 可以问什么 | 下一步 |
| --- | --- | --- |
| Steinmetz 2019 | 左右对比度差相同，两边对比度同时提高时，最终选择分布是否改变？ | 优先核对 `Cori_2016-12-14`。有场次记录，尚无逐格计数。 |
| Franke & Willeke 2022 | 固定光点位置，绿色通道的效应是否随紫外通道或瞳孔大小改变？ | 先确认复用条款和同位置强度组合。 |
| Ding 2026 | 一幅图中的两个视觉子区对同一细胞有无非加性效应？ | 先确认许可、同图空白和试次对应表。见[给 Andreas 的问题](andreas.md)。 |

## Steinmetz：先查一个场次

首跑用 `Cori_2016-12-14`。作者的 [ALF 格式](https://github.com/nsteinme/steinmetz-et-al-2019/wiki/data-files)把每个字段放在一个文件中。普通模式需要 5 个主动试次文件，可另读 2 个被动重放文件。片段模式固定读取全部 7 个文件。

| [已查证] 官方入口 | 文件大小与首跑适用性 |
| --- | --- |
| [ONE v3](https://api.figshare.com/v2/articles/9974357/versions/3) · [文件 30626811](https://api.figshare.com/v2/articles/9974357/files/30626811) | 首选。ZIP 共 8,859,697,891 字节，目标 7 个文件分别压缩，只需传 2,123 字节。 |
| [主包 v2](https://api.figshare.com/v2/articles/9598406/versions/2) · [文件 17387882](https://api.figshare.com/v2/articles/9598406/files/17387882) | `spikeAndBehavioralData.zip`，8,862,131,563 字节。ZIP 只有一个压缩条目 `allData.tar`，不能直接按场次取文件。 |
| [单场 NWB v1](https://api.figshare.com/v2/articles/11274968/versions/1) · [文件 19903865](https://api.figshare.com/v2/articles/11274968/files/19903865) | `Steinmetz2019_Cori_2016-12-14.nwb`，311,808,502 字节。已查到试次字段名，未核对取值。脚本不能直接读取。 |

[已查证] 主包和 NWB 的 Figshare 元数据均标为公开、无禁运、允许下载。两者的 `license` 字段为空，[主包登记](https://api.datacite.org/dois/10.6084/m9.figshare.9598406.v2)和 [NWB 登记](https://api.datacite.org/dois/10.6084/m9.figshare.11274968.v1)均标为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，未见额外事前申请要求。复用时署名 Steinmetz 等人，引用[主包版本](https://doi.org/10.6084/m9.figshare.9598406.v2)或[实际使用的 NWB 版本](https://doi.org/10.6084/m9.figshare.11274968.v1)及[论文](https://doi.org/10.1038/s41586-019-1787-x)，注明许可和所做筛选。

不要用[作者仓库](https://api.github.com/repos/nsteinme/steinmetz-et-al-2019/git/trees/master?recursive=1)中的 `Cori_2016-12-14_hasLeft.npy`、`_hasRight.npy`、`_hasNone.npy` 替代试次表。这三个[筛选向量](https://github.com/nsteinme/steinmetz-et-al-2019/blob/master/behavior/inclusionData/getIncludedTrials.m)不提供左右对比度。

### ONE v3：本轮下载的 4 个片段

来源：Nick Steinmetz、Peter Zatka-Haas、Matteo Carandini、Kenneth Harris、Cyrille Rossant，[Distributed coding of choice, action, and engagement across the mouse brain，Figshare ONE v3](https://doi.org/10.6084/m9.figshare.9974357.v3)，[DataCite 登记](https://api.datacite.org/dois/10.6084/m9.figshare.9974357.v3)为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本次仅截取单场指定字段，保留原始压缩字节，未改编码。复用时注明作者、版本、许可、筛选和[论文](https://doi.org/10.1038/s41586-019-1787-x)。

[已查证] [下载地址](https://ndownloader.figshare.com/files/30626811)的 HTTP HEAD 返回 403，但按字节范围请求的 GET 返回 206。ZIP 中央目录起点为 8859325681，目标路径为 `9974357/nicklab/Subjects/Cori/2016-12-14/001/alf/`。本轮文件在 `exploration/runs/steinmetz_30626811_Cori_2016-12-14/`，文件名中的范围从 0 开始，含首尾，含 ZIP 本地文件头。

| 文件名 | 字节 | 对应字段（均加 `.npy`） |
| --- | ---: | --- |
| `32411615-32412247.part` | 633 | `passiveVisual.contrastLeft`、`passiveVisual.contrastRight` |
| `204883715-204883901.part` | 187 | `trials.included` |
| `204887335-204887937.part` | 603 | `trials.repNum`、`trials.response_choice` |
| `204889768-204890467.part` | 700 | `trials.visualStim_contrastLeft`、`trials.visualStim_contrastRight` |

如需重取，仅做以下传输（zsh，curl 8.4+）。使用新目录，限制单次传输大小，只接受返回码、长度和范围均匹配的响应。不要保存跳转后的临时签名地址。

```zsh
(
  set -e
  dest=$(mktemp -d ./Cori-30626811.XXXXXXXX)
  print -r -- "$dest"
  for span in 32411615-32412247 204883715-204883901 204887335-204887937 204889768-204890467; do
    size=$(( ${span#*-} - ${span%-*} + 1 ))
    receipt=$(curl -q -fsSL --proto '=https' --max-redirs 4 --max-time 30 \
      --range "$span" --max-filesize "$size" -o "$dest/$span.tmp" \
      -w '%{response_code} %{size_download} %header{content-range}' \
      https://ndownloader.figshare.com/files/30626811)
    [[ "$receipt" == "206 $size bytes $span/8859697891" ]] || exit 1
    mv -n "$dest/$span.tmp" "$dest/$span.part"
  done
)
```

### 在 Mind 上清点

将 4 个片段传到 Mind 仓库下的同名目录（`runs/` 不随 Git 同步）。在仓库根目录先建日志目录，再提交。仅在 Slurm 计算节点解压、检查数组和清点，不在本机或登录节点运行 Python。

```sh
mkdir -p exploration/runs/logs
sbatch exploration/pilot.sbatch neural --session-dir exploration/runs/steinmetz_30626811_Cori_2016-12-14 --one-parts
```

[片段读取器](one_parts.py)按中央目录固定的偏移、完整路径、压缩和原始长度、CRC32 核对每个条目，限制解压大小。仅在作业临时目录新建这 7 个文件，交给原脚本以 `allow_pickle=False` 读取，结束后清理。缺片、校验失败或数组不合规均停止，不写本次清点结果。片段不能用整包 MD5 校验。文件名和片段长度已核实，数组能否解析仍待计算节点确认。

如果已有解压的单场 ALF 目录，仍可用原命令：

```sh
sbatch exploration/pilot.sbatch neural --session-dir "${session_dir:?请先指定单场次目录}"
```

作业会设置输出目录。以下是计算节点上的等价接口，仅用于说明参数：

```sh
python -m exploration.neural.coverage --session-dir "$session_dir" --out-dir "$out_dir"
```

[coverage.py](coverage.py) 用 Python 3.10 和已有的 NumPy，不联网、不递归搜索。只读下表的试次向量，按相同行号对齐，不读取放电。输出目录可新建或已存在，须在输入目录以外。只新写 `coverage.json`，同名文件存在即停止。统一作业路径为 `exploration/runs/<job_id>/results/coverage.json`。

| 文件（均加 `.npy`） | 含义和限制 |
| --- | --- |
| `trials.visualStim_contrastLeft`、`trials.visualStim_contrastRight` | 左右对比度比例，0 为空白，0.5 即 50%。按 $10^{-6}$ 精度取整后配对。 |
| `trials.response_choice` | 最终登记的 +1 左、-1 右、0 无响应（NoGo）。零值保留，不代表绝对静止。 |
| `trials.included` | 是否通过任务参与度筛选。未包含原论文的运动时间筛选。 |
| `trials.repNum` | 任务会重复呈现一些难度较低的条件和空白条件。作者的字段说明未给出首次呈现的编码，目前未知。按原码计数，不把这些重复当独立抽样。 |
| `passiveVisual.contrastLeft`、`passiveVisual.contrastRight` | 同样是比例。单独计数被动重放，不与主动试次按行配对。普通模式中两文件均无则记 null，缺一则报错。片段模式要求两者齐全。 |

主动文件必需且等长。被动两列也须等长。非有限值、越界对比度、异常选择码和超过 64 档的主动输入会停止清点。先查格式，不用零填补缺失。

### 如何读结果

1. `grid` 在本场主动任务左右出现过的强度并集上列全组合，空格计 0。`all` 和 `included` 分别列全部、通过参与度筛选的总数、三种选择数和 `repNum` 频数。`mirror_n` 为左右互换后的入选数，同值时为空。`passive` 只报同格重放数。
2. `same_diff` 列出至少有两种总量 $s=L+R$ 的有符号差值 $d=L-R$，每格至少一次入选。零差用于另查等强度条件，双空白单列，不作为方向判断。
3. `pairs` 只取 $d>0$ 且两个总量都能左右互换的四格。`counts` 依次是低总量左强、低总量右强、高总量左强、高总量右强的入选数。例如 $(0.25,0)$ 和 $(0.5,0.25)$ 及各自镜像，差的绝对值都是 0.25。例子不代表已观察到这些格。
4. 任一组四格各有至少 10 次入选，`has_eligible_pair` 才为真。10 次仅用来筛查可行性。若不满足，记下缺格或不足，换下一场独立清点，不跨场拼格。若满足，先核对 `repNum` 编码，排除任务安排的重复呈现后再查同一门槛，决定是否做行为分析。

拿到输出后，逐格核对 `left + right + nogo = n`，各格 `included.n` 之和应等于 `n_included`。总量与有符号差值可还原每格：$L=(s+d)/2$，$R=(s-d)/2$。用这两式在 `grid` 查回每组 `counts`，确认左右顺序。

后续评估（脚本不做）：固定差值和方向，算高总量减低总量的三项概率差（选强侧、选弱侧、NoGo），分母含 NoGo。两个方向先分别报，再等权平均。若有多组，预先选最小非零绝对差及该差可用的最低和最高总量。每只动物内先汇总场次，再按动物估计不确定性。单场只看可行性。即使差异成立，也只说明差值不能单独解释行为，仍需比较左右各自的非线性加和模型。

[已查证] 后续若研究放电，`spikes.times.npy`、`trials.visualStim_times.npy`、`passiveVisual.times.npy` 共用秒时钟。`spikes.clusters.npy` 从 0 索引细胞簇，作者建议 `clusters._phy_annotation.npy` 至少为 2（含未分类，不全是确认的单神经元）。用 `wheelMoves.intervals.npy` 和 `wheelMoves.type.npy` 查首动。作者[运动筛选示例](https://github.com/nsteinme/steinmetz-et-al-2019/blob/master/behavior/findMoveTimes.m)默认方向运动窗为刺激后 75-400 毫秒，检查无运动的窗口为 -100 到 400 毫秒。不能拿最终选择时间代替首动。主动与被动只比较同格、同一稳定单元、相同刺激后窗口的响应；缺被动文件便放弃此对照。

## Franke & Willeke：先确认同位置的强度组合

[已查证] [作者仓库](https://gin.g-node.org/cajal/Franke_Willeke_2022)共 50 次扫描，分 ImageNet、dotmap 和 decoding，50 不是 dotmap 数量。[dotmap 说明](https://gin.g-node.org/cajal/Franke_Willeke_2022/raw/master/dotmap%20scans/README.md)描述的是稀疏彩色光点的 HDF5 文件。[目录页](https://gin.g-node.org/cajal/Franke_Willeke_2022/src/master/dotmap%20scans)本次返回 404，未确认具体文件名、可下载状态或各扫描条件。仓库 ZIP 可能只含占位文件。

| 字段 | 作者给出的维度与含义 |
| --- | --- |
| `dot_x_pos`, `dot_y_pos` | 各为 1 × 试次，横坐标 0-7，纵坐标 0-4。 |
| `cond_trials` | 1 × 试次 × 通道，绿色与紫外（UV）强度，8 位码值。通道顺序、背景码及物理光强标定未核实。 |
| `pupil_trials`, `locomotion_trials` | 各为 1 × 试次，平均瞳孔大小和跑速，未注明单位。扩瞳扫描没有瞳孔列。 |
| `activity_trials` | 神经元 × 试次，平均活动，未注明单位。该页未给跨扫描细胞映射。 |

[已查证] [README](https://gin.g-node.org/cajal/Franke_Willeke_2022/raw/master/README.md)写 CC BY-NC-ND 4.0，要求研究前联系、发表新分析前申请许可。[LICENSE](https://gin.g-node.org/cajal/Franke_Willeke_2022/raw/master/LICENSE)写 CC BY-NC-SA 4.0，[datacite.yml](https://gin.g-node.org/cajal/Franke_Willeke_2022/raw/master/datacite.yml)写 CC BY 4.0。先请[论文](https://doi.org/10.1038/s41586-022-05270-3)作者确认适用条款及许可范围。确认前不读试次做新分析。

获准后固定扫描、细胞行和位置，列绿色 × UV 的实际码值和有效呈现次数。若两个通道只沿一条轨迹联动，停止双输入检验。至少有两个绿色档和两个 UV 档完全交叉，四格各有 5 次有效呈现，才试算下文的四格差。此处 00 指两通道均取较低档，不能把码值 0 自动当背景。若要比较瞳孔状态，用该场有效瞳孔值的下、上三分位组，边界相同则停止分组。两组的相同四格都要过门槛并有跑速重叠。瞳孔与跑速只作观测变量，缺瞳孔时不以扩瞳标签代替测量值。

## Ding：先分清同图重复和不同变体

[已查证] [数据登记](https://api.datacite.org/dois/10.12751/g-node.w7feq2)与 [GIN README](https://gin.g-node.org/cajal/microns-vei-2025/raw/master/README.md)均列 CC BY 4.0。README 另要求新分析或发表须联系作者并取得明确许可。本项目等书面确认后再处理数据。以下是[公开文件清单](https://gin.g-node.org/cajal/microns-vei-2025/src/master/source_data)及[逐表说明](https://gin.g-node.org/cajal/microns-vei-2025/raw/master/source_data/README.md)。文件共用前缀 `neurostatic_pilot_analyses__`。

| 文件后缀 | 用途 |
| --- | --- |
| `new_confusion_matrix__frame.sql`（表 9） | 实际呈现图像及行位置。按扫描和刺激子类核对 `condition_hash`、`row_id`、`num_trials`。 |
| `new_confusion_matrix__matrix.sql`（表 10） | `all_response` 依次为图像、细胞、试次。核对细胞列 `col_id` 到实测单元的映射。 |
| `d_e_i_closed_loop_summary_results__neuron.sql`（表 11） | `matched_distance`、`matched_corr`。结合另列的 `closed_loop_bad_matching_neurons_by_visual_inspection_on_summary_images.pickle` 核对跨扫描匹配。 |
| `d_e_i_closed_loop_summary_results__subtype.sql`（表 12） | 按子类分列 `real_response` 和 `model_response`，只能用前者作实测响应。 |

[已查证] [扩展图 6](https://www.nature.com/articles/s41593-026-02213-3#Fig12)的仓库清单列的是表 6、9、11、12。要查每张图的真实重复还需对照表 10。[作者建表代码](https://github.com/cajal/microns-vei-2025/blob/master/staticnet_pilots/analyses.py#L625-L750)按子类重排细胞列，两个来源细胞可匹配同一实测单元。清单未单列 `NewConfusionMatrix.Unit`。不能假定同列号始终指同一细胞。代码的 `norm_method=3` 以各细胞图像响应的标准差为除数，不是原始放电率。

[已查证] [汇总代码](https://github.com/cajal/microns-vei-2025/blob/master/staticnet_pilots/analyses.py#L801-L863)设 `n_repeats=20`。对 `fixed_part`、`variable_part` 等从试次轴取值，另一分支把图像行重排为每细胞 20 项。因此仅凭数组长度 20 无法判断某母图重复了 20 次。代码中的空白归一化分支也不能证明数据包给出了配对空白。以上字段据作者示例，未逐个核对 SQL 导出的列。

获准后先要一场的对应表：扫描、实测细胞、源细胞、刺激子类、母图、遮罩、背景、实际图片和呈现编号。按作者质控排除误配和重复映射。遮挡与替换分开；`fixed_swap`、`variable_swap` 等标签需核对原图和供体，不能直接当单侧。只有同一细胞、同一母图、同一遮罩和背景下的空白、仅 A、仅 B、A+B 各至少 5 次有效呈现，才试算：

$$
I=\bar y_{AB}-\bar y_A-\bar y_B+\bar y_{00}.
$$

只把同一图像的不同呈现计为重复。缺空白只报完整图减单侧图的遮挡效应；缺母图或细胞对应则停。若后续能留出整组母图，再比较灵活加性模型和含交互模型对未见母图的预测误差。四格差只描述所测视觉刺激下的非加性，不能定位树突运算或证明 XOR。
