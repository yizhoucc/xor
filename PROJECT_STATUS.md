# 项目状态（2026-12-25）

## 执行环境规则

- **本项目本地不运行测试或实验。** 本地仅用于代码/文档编辑、静态查看和结果整理；所有测试、验证与训练必须通过 Mind Cluster 的 Slurm 调度执行，严禁在 cluster 登录节点直接运行。

## 双输入整合：三条研究路线（2026-12-25，准备阶段）

新工作集中在 `exploration/`。长期维护[中文 HTML 草稿](exploration/index.html)，目录和使用方式见[探索说明](exploration/README.md)。本轮准备三条路线的先导实现，核对公开资料。强干扰只作示例，不再优先考虑。

1. [已有权重](exploration/existing/README.md)：分解学到的双输入函数，在不同模型间互换，检查哪些输入需要选择性计算。
2. [合成任务](exploration/synthetic/README.md)：检验单元与网络如何分工、信息在哪一步压缩，以及单元间的差异（异质性）何时有用。
3. [神经记录](exploration/neural/README.md)：核对 Steinmetz、Franke 和 Ding 的公开资料能确认哪些刺激组合及重复次数，整理拟向 Andreas Tolias 询问的问题。尚未联系研究者。

队列负责人确认，本轮仅尝试一次 SSH 连接，访问 Mind Cluster 的 22 端口时超时。`squeue` 未执行，实时队列未核对。本轮未提交 Slurm 作业，未运行测试或实验。待有新实验结果后再同步更新 `RESULTS_CN.md` 和 `RESULTS_EN.md`。

以下为历史记录，选题和优先级以上述三条路线为准。

## 双输入整合选题（2026-12-23，待选）

- [研究盘点](exploration/notes/xor_research_inventory_cn.md)记录上轮审查。[组合选题](exploration/notes/xor_research_combinations_cn.md)先列出研究 A 和 B 各自做了什么，再问两者结合后还有什么问题没回答。
- 首选：强干扰下，在同一冻结回路中分时替换学到的双输入规则，能否预先预测并改变无关证据对选择方向的影响？另列已有数据复核和生物学候选方向。均待选，未提交或启动实验。
- 掩码语言建模（MLM）的结果来源、验证集与测试集的指标口径待单独核对，保留原结果。唯一一次 SSH 连接超时，`squeue` 未执行，实时队列未核对。

## 当前任务：双输入整合论文提纲（2026-12-21，待审）

- [中文论文提纲](exploration/notes/dual_input_paper_outline_cn.md)已起草，等用户先读。主线是从小型情境决策 RNN 提炼双输入简式，提前锁定高干扰下的错误预测，用同一个冻结宿主比较原函数、简式和普通表现匹配的强替代。
- 人工乘积和 SwiGLU 宿主的结果用于校验已知规则恢复；高干扰实验、Ding 数据覆盖核查和可选的 MICrONS 分析均未启动。本轮无新提交或启动的 Slurm 作业。
- Cluster 未核对：本轮唯一一次只读 SSH 尝试在连接 `mind.cs.cmu.edu:22` 时超时，`squeue` 未执行，未重试。

## 当前讨论：细胞记录与二输入整合（2026-12-21）

- [内部研究备忘录](docs/neural_data_and_research_direction.md)汇总 Tolias 相关数据的开放范围、可向作者索取的记录，以及合作讨论中推荐的 *Nature Machine Intelligence* 论文及其验证设计。
- **当前优先级**：先核查 Ding 2026 同细胞的闭环条件与重复覆盖，再评估 MICrONS mm³ 单一扫描的 `pre₁, pre₂ → post` 三元组覆盖。计算侧建议从一个情境决策 RNN 任务开始，用冻结宿主的算子替换检验预先锁定的强干扰预测。
- **启动状态**：目前为研究选项整理，数据分析和实验尚未启动，未提交 Slurm 作业。
- **Cluster 核对**：本轮首次只读检查中，SSH 连接 `mind.cs.cmu.edu:22` 超时，`squeue` 未执行，实时队列未知。

## 当前任务：Tolias cells-and-networks 深挖（2026-12-17，已完成）

- **概念边界**：XOR 是候选的多输入功能映射，不是连接类型。连接描述细胞和突触的结构关系，XOR 描述输出如何依赖多路输入。
- **MICrONS 可提供的证据**：有向突触、突触前和突触后细胞 ID、layer、area、dendritic compartment、synapse location，以及部分细胞的功能活动和 digital twin。它没有双输入联合刺激条件下的树突或胞体二维响应面，因此不能直接识别 XOR、乘法或 gating 等局部算子。
- **近期可行方向**：公开 MICrONS pilot。构造 `(pre1, pre2 -> post)` triplets，按 same-branch、compartment、cell type 和 functional similarity 分组，只做观察性的 operator prediction。该分析不能提供机制或因果证明。
- **机制验证要求**：在 Tolias lab 对两路输入做正交干预，同时进行 whole-cell 或树突记录，再对同一细胞开展闭环验证。
- **禁止表述**：不得声称 MICrONS 已经证明皮层神经元执行 XOR。
- **实验状态**：本轮为文献与概念研究，没有提交或启动实验 job。
- **Cluster 核对**：已尝试通过 SSH 执行只读命令 `squeue -u yizhouc3`，但在主机密钥校验阶段失败（`Host key verification failed`），远端命令未执行，因此实时队列状态未知。未修改 SSH 安全设置。

## 当前任务：Andreas Tolias 研究（2026-12-17，已完成）

- **核心结论**：Tolias 的研究路线从灵长类 single-unit 与 chronic multitetrode recording，发展到 population coding 与 brain-state analysis，再到 cell-resolved two-photon imaging、model-in-the-loop 闭环实验、MICrONS functional connectomics 和跨动物 foundation models。
- **用户关注的首读论文**：Tolias 2007、Reimer 2014、Walker 2019、MICrONS 2025、Wang 2025、Ding 2026。
- **范围**：本轮完成文献研究，没有启动新实验，也没有修改 `RESULTS_CN.md` 或 `RESULTS_EN.md`。
- **Cluster 核对**：已尝试通过 SSH 执行只读命令 `squeue -u yizhouc3`，但在主机密钥校验阶段失败（`Host key verification failed`），远端命令未执行，因此实时队列状态未知。没有提交或启动任何 Slurm 作业，也没有在登录节点运行任务。

## 当前任务：贡献优先版论文的同页中英文版本（2026-11-19，已完成并独立验证）

- **中文基线**：`docs/paper_reframed.html`。
- **目标**：在同一 HTML 中新增完整英文 section，并提供中英文页内锚点跳转。英文只翻译现有中文内容，不改变章节结构、数字、图表顺序或 claim。
- **范围**：本任务只修改论文页面及必要的页内导航，不启动新实验，不更新 `RESULTS_CN.md` 或 `RESULTS_EN.md`。
- **Cluster 核对**：已尝试通过 SSH 执行只读命令 `squeue -u yizhouc3`。当前会话可以连接 `mind.cs.cmu.edu`，但 ed25519 公钥认证失败，远端命令未执行，因此本轮无法确认实时队列状态。没有提交或启动任何 Slurm 作业。
- **Web 指南**：`modern-web-guidance` 检索命中 `scrollspy`。本任务采用其中的基础锚点规则：导航使用 fragment link，目标使用唯一且匹配的 `id`，目标可通过 `tabindex="-1"` 接收焦点。自动 scrollspy 高亮不属于需求，且原生 CSS 在 Safari 不受支持，因此不纳入本次实现。
- ✅ **翻译完成**：`docs/paper_reframed.html` 现含完整中文与英文 section。英文逐段对应标题、摘要、引言、相关工作、结果、讨论、方法、附录、图注、表格和 25 条参考文献说明；中文正文完整保留。
- ✅ **双语结构完成**：顶部使用 `中文 | English` fragment links；两个版本分别使用 `chinese-version` 与 `english-version`，均设置语言属性与 `tabindex="-1"`。英文引用使用 `en-ref-1` 至 `en-ref-25`，citation 高亮和图片加载后的跳转校正同时支持中英文。
- ✅ **本轮静态自检通过**：HTML 标签结构可解析；每版 11 张图，共 22 张；每版 25 个 reference id，共 50 个；中英文各 33 个 citation 均无断链；两版数字 token 完全对应；无重复 id、em dash 或 en dash。未运行本地实验。
- ✅ **独立验证完成**：发现原编号为 `1-5、6a、6b、7、8、A1、A2`，不满足连续编号要求。已同步改为中英文 `1-11`。复核确认 doctype/head/body、双语 section、fragment link、22 张图片及固有尺寸、50 个 reference id、66 个 citation、外部论文链接、章节覆盖和全部数字一致；三处数字次序差异仅来自翻译语序。英文保留“两类宿主与当前协议”的范围限制，并将结果写为 recovery 而非 discovery，未把两位小数相同写成统计等价。未运行本地实验。

## 当前任务：中文论文双版本修订与独立复核（2026-10-20，已完成）

- ✅ **版本 A，保留现有结构，已完成**：输出为 `docs/paper_corrected.html`，共同基线 `docs/paper.html` 未修改。该版本保留原有章节顺序、研究 framing、神经科学篇幅、11 张图、25 条可点击参考文献和引用跳转脚本，全文按 writing-style 与 humanizer 规则重写。
- 版本 A 已修正以下技术表述：函数标签只比较 multiplication 与 scaled SwiGLU 的 R²，Poly2/Poly3 仅作描述拟合；0.9976-0.9993 与 0.9853-0.9912 明确为分组平均 R² 范围，逐条件范围分别为 0.9949-0.9996 与 0.9830-0.9938；Friedman p=0.392 只写为未检测到总体差异；scratch 证据不进入摘要确定结论；SwiGLU 恢复、Poly3 替换和神经科学动机均按证据范围降级。
- 版本 A 静态验证通过：HTML 可解析，11/11 图片存在，25/25 reference id 存在，38 个正文 citation 均能解析到 25 个 reference target，样式和 citation JS 与基线一致，全文无 em dash 或 en dash。未运行本地实验。
- ✅ **版本 B，贡献优先重构，已完成**：输出为 `docs/paper_reframed.html`。正文按宿主算子恢复、表示与优化分离、固定 Poly3 替换、原论文复现与跨架构边界的顺序重排，最强的 40 条件宿主干预位于第一项结果。版本 B 将软 XOR、门控与神经科学类比明确归于 Yoon 等原工作，同时在引言和 Discussion 保留树突多输入计算的结构动机及其解释边界。
- 版本 B 的核心数字已与审计文件逐项核对：Bilinear 20/20 恢复 multiplication，SwiGLU 20/20 恢复 SwiGLU 类函数；frozen InnerNet 与 SwiGLU 容量基线报告到两位小数均为 77.38 PPL；未融合 Poly3 相对 InnerNet 提速 2.68 倍、准确率下降 3.63 个百分点、仍比 SwiGLU 慢 2.46 倍；WikiText-2 d=128 的 InnerNet、GELU 与 SwiGLU 分别为 95.26±1.00、96.82±1.19 与 92.98±1.14 PPL。
- 版本 B 静态验证通过：标准 HTML parser 可读取，11/11 图片存在，25/25 reference id 完整，25 篇文献均有正文 citation 且无缺失 target，正文图号与 caption 一致，全文无 em dash 或 en dash，也没有使用“自动发现 SwiGLU”“全局最优”“下一代算子”等越界表述。未运行本地实验。
- **独立复核修复完成**：continued SwiGLU 为 77.38±0.54，joint InnerNet 为 76.84±0.40；自编码器 MNIST、FashionMNIST、CIFAR-10 的 MSE 降幅分别为 42.8%、11.1%、25.4%，CIFAR-10 ReLU baseline 为 0.01086；WikiText-2 LSTM 改用 canonical audit 主口径，InnerNet 为 103.28±0.62，standard 为 104.34±0.60。语言模型口径统一为每个 seed 先取记录期最低验证 PPL，再计算跨 seed 均值和 population SD。
- **文档同步说明**：共同基线 `docs/paper.html` 未修改。`RESULTS_CN.md` 与 `RESULTS_EN.md` 中存在同一组 AE 与 ivs_d128 旧数字，因此按项目文档规则同步修正，并补充 frozen-host 结果不是统计等价性检验的边界。
- **Cluster 核对**：本轮通过 SSH 查询 `squeue -u yizhouc3`，队列为空。当前没有 PENDING 或 RUNNING 作业，本轮不启动新实验。

## Codex 发表前审计（2026-07-26）

- 工作分支：`codex/publication-audit`；开始前快照：`e4d4e9a`（已推送 `main`）。
- 当前范围：先核对原论文公平性协议，再做结果源审计、canonical manifest 和配对统计；不把部署闭环、长实验或新增任务作为投稿前置条件。
- 原论文协议已核对：原论文按总参数量调整 baseline 宽度；本项目 MLP/CNN 参数匹配思路一致。Transformer 现有比较是 same-width 而非 total-parameter-matched，这只限制性能增益措辞，不影响 SwiGLU-like interaction 的发现结论。
- 原论文同样没有部署闭环，只通过函数拟合和结构统计汇报发现；当前不新增部署实验。
- 配对统计工具已完成：新增 paired t-test、Wilcoxon、Cohen's dz、bootstrap CI 和非有限 pair 报告，并保留独立样本模式。5-seed same-width Transformer 示例中，`GELU-InnerNet=+1.558 PPL`（paired-t p=0.05095），`SwiGLU-InnerNet=-2.280 PPL`（p=0.00917）；正式结果需同时报告 raw seeds 和非参数检验。
- 本地结果 inventory/manifest 已生成：510 个实验、1708 行指标；**441 raw-verified、69 incomplete、0 completed-no-result**。已纳入统一 runner 之外的 deploy、Seq-MNIST、warm-start 与 PPO 结果；PPO 现在显式记录每个 seed 的最后20个评估点均值。自动分组得到 306 个可汇报指标组、0 个同配置 seed 冲突；另检测到 1 个实验命名碰撞（`mlp_mnist_relu` 同名但分别为 64-width 未匹配版与 112-width 参数匹配版）。
- ✅ **SSH 取证已完成（Claude，2026-07-26）**：
  - CNN CIFAR-10 2-arg seed 42 已从集群拉回，`test_accuracy=0.7969`（**79.69%**，非之前反推的 79.68%），日志确认，现为 **raw-verified**。五个 seed 齐全，mean=78.57%（popSD 0.74 / sampleSD 0.82）。
  - 4 个旧 job 终态：547111 FFN deploy **TIMEOUT**（未完成，innernet 仅 4 seed、distilled 空）；547112 CNN deploy COMPLETED；547208 Seq-MNIST 诊断 COMPLETED；547209 bark COMPLETED。队列现已空。
  - PTB non-shared 冲突已用原始 `exp/warmstart_nonshared/results.p` 解决：InnerNet 162.49 vs 自身 SwiGLU baseline 164.59（5/5 赢，-2.11，paired-t p=0.037）。旧表的 162.64/-1.95 是混用了 shared 实验的 SwiGLU(162.22) baseline，已更正。
  - 6/27 后集群新结果仅 3 个（两个 deploy json + 一个 tanh test_results，均非核心分类）。
- 详细计划、证据和逐步改动记录：`docs/CODEX_PUBLICATION_AUDIT.md`。
- ⚠️ **2026-07-30 发现证据更新**：SwiGLU-host cross-init 显示四种 InnerNet 初值均得到 SwiGLU R²≥0.98，但 Bilinear-host 因果实验给出相反边界：4 个完成的 joint seeds 无论 random/multiply init 均保持纯乘法（mult R²≈0.998–0.999，SwiGLU R²≈0.51–0.56），同时 PPL 从 host 79.60±0.31 降至 73.51±0.37 / 73.72±0.35。结论是 learned surface **依赖 host/optimization basin**，现有证据不支持 network-independent SwiGLU attractor。cross-init 多 seed补跑因 GPU 架构不兼容失败，尚待在兼容节点完成。

## 核心结论

- InnerNet 在没 skip 保护的位置有效（CNN, AE, TF FFN, ResNet internal）
- Warm-start 后 InnerNet 在 **10/11** 任务上赢或持平 SwiGLU；从头训练的差距至少部分来自联合优化
- **冻结宿主中能逼近 SwiGLU 解**（ivs_d128 最终结果：SwiGLU 77.38±0.54 vs Frozen InnerNet **77.38±0.51**；均值报告到两位小数相同，未做统计等价性检验）
- 模型越大 InnerNet 优势越小：d=64 赢 3.3%, d=128 赢 1.6%, d=256 从头训反转为输（GPT d=256: ~76.2 vs GELU ~72.6）
- **从头训一致输 SwiGLU**：scratch_init 2 seeds 确认 SwiGLU > Gaussian > Random > Multiply
- **大模型 finetune 替换不可行**：Qwen 2.5-0.5B 替换后 acc 从 89% 掉到 80%
- 适合场景：小模型 / on-device, warm-start finetune（非直接替换）, 架构搜索
- Non-shared（每层不同 InnerNet）比 shared 效果更好（PTB -2.11 vs -1.04，配对 5/5 赢），参数差可以忽略
- **Multiply-init MLM 大幅赢**：MultInit 15.93±0.21 vs SwiGLU 19.09±0.27（-16.6%，5 seeds）
- **初始化不影响收敛终点**：4 种初始化都收敛到 ~71.7-72.6（Wiki d=128），都大幅赢 SwiGLU ~77.3
- **约束 SeqMinGatedRNN**：去掉 `W_c` 后，8/9 个实际训练 seed 成功，最佳准确率 **98.44±0.22%**（popSD，范围 98.10–98.83%）；1 个 NaN，另有 1 个未进入训练的 infrastructure OOM。参数降至 21K，但标准 gate 表面仍不可辨识。

## 论文定位（已定 — 2026-06-27）

### 相对原论文（Yoon/Kim/Orhan/Pitkow, IEEE Access 2022）的新意

**原论文范围/结论**：只测 MLP+CNN，只在 MNIST/CIFAR-10 上，结论温和——参数匹配下比 ReLU 学得快一点、略好、更鲁棒 + 生物学动机。本质是一篇"受生物启发的更好激活函数"。

**我们超出的部分**：
- **架构广度**（原论文完全没碰）：Transformer FFN、LSTM、RNN(Seq-MNIST)、AE、ResNet/VGG/WRN、ViT、MLP-Mixer、PPO、Masked LM、GPT —— 10+ 架构。
- **新增结论**：① 显式 SwiGLU warm-start 在任务优化后保持为缩放 SwiGLU；② 加法记忆 + 二元交互在 Seq-MNIST 成功 runs 上达到约 98%，但标准 gate 表面不可辨识；③ 位置决定效果；④ 冻结宿主与联合训练可区分表示能力和优化路径；⑤ scaling 反转；⑥ learned-surface distillation。当前证据不支持“从无信息初始化独立再发现 SwiGLU/gate”。

### 当前证据支持的 Story：**可微的架构探针**（NOT "a better activation function"）

⚠️ **绝不卖"更强的激活函数"**。理由：我们自己的数据显示 InnerNet 从头训在现代/大模型上普遍打不过 SwiGLU，直接替换又慢又掉点（Qwen -9%）。若按"better activation"写，reviewer 会说"和 IEEE Access 2022 一样、marginal、不 scale、推理慢、没价值"。

✅ **现有证据支持“architecture probe / hypothesis generator”**：用 InnerNet 替换激活，训练后分析二维表面和功能边界。要升级成“architecture discovery”，至少需要多 seed、非 SwiGLU 初值的 checkpoint 显示同一闭式算子，并排除 warm-start 先验。部署不是投稿前置，但也不能用 warm-start retention 代替 discovery 证据。

标题方向暂改为："Two-argument activations as probes of learned feature interactions"；补足无信息初始化证据后再考虑 "rediscover"。

（辅助角度，备用，不作主线）Efficient finetuning（替换 +97 参数，和 LoRA 互补）；Understanding activation functions（优化比表达能力更关键 / 位置决定效果 / 小模型受益更大）。

## 已修复的问题

- **U20 param sharing bug**：之前 Transformer/ResNet/WRN 的 InnerNet 每层各一个没共享。已修复，重跑。修复后结果和之前差不多（d=64: 112.66→112.83），说明影响不大，但 sharing 是论文基本设计。CNN/MLP/AE/VGG/LSTM/PPO 不受影响。

## 集群状态（2026-09-25）

当前 `squeue -u yizhouc3` 为空；U35 hidden-dim 消融四档结果均已完成并拉回。

### U35 InnerNet hidden-dim 消融：✅ 完成

- **验证 job 682890**：✅ COMPLETED（1m42s，CPU partition）；h=8/16/64 均通过模型构建与一次 forward/backward，参数量分别为 1,186,569 / 1,186,601 / 1,186,793。
- 新配置：`config/experiments/transformer_wikitext_2arg_innerh{8,16,64}.yaml`；均严格复用 canonical WikiText-2 d=128、10 epochs、5 seeds（42–46）协议，只改变共享 InnerNet 的 `inner_hidden`。
- h=32 直接复用现有 canonical 5-seed 结果 **95.26±1.00 PPL**，不重复训练。
- **h=8 job 682891**：✅ COMPLETED（10h54m），**96.17±0.95 PPL**；相对 h=32 差 +0.91 PPL，paired-t p=0.107、Wilcoxon p=0.125。
- **h=16 job 682892**：✅ COMPLETED（15h39m），**95.76±0.64 PPL**；相对 h=32 差 +0.50 PPL，paired-t p=0.482、Wilcoxon p=0.8125。
- **h=64 job 682895**：✅ COMPLETED（53h02m），**95.09±1.15 PPL**；相对 h=32 改善 0.17 PPL，paired-t p=0.708、Wilcoxon p=0.625。完成 Bark job **682896** 已触发。
- 四档原始 `lm_results.p`、config 和日志均已拉回对应本地 exp 目录；完整汇总见 `results/audit/inner_hidden_ablation.json`。当前 `LMRunner` 不保存该实验族的模型 checkpoint，因此远端没有 checkpoint 文件可拉回。
- 首次 h=64 job **682893** 在启动 32 秒后取消：旧验证模式把 h=64 config hash 留在 `exp/_validate_tmp`，训练 dedup 因而误认临时目录为可续跑实验。该 62KB 临时目录已可恢复地归档到 `/user_data/yizhouc3/xor_u35_validation_artifacts/validate_tmp_682890_h64_collision`，没有结果纳入分析；清理后重提为 682895。
- dedup 污染已在提交 **a44195f** 修复：验证目录改用系统临时目录，不再位于 `exp/`。修复验证 job **682897** ✅ COMPLETED（11秒，CPU partition），日志确认使用 `/tmp/xor_validate_*` 且 validation PASS。
- 完整结论：h=8/16/32/64 的均值为 **96.17/95.76/95.26/95.09 PPL**，Friedman p=0.392。性能在 h=16 后进入平台，h=64 没有可测得的收益，却比 h=8 慢4.86×。n=5 足以作为“宽度收益很快饱和”的辅助消融，不足以证明严格统计等价；按预设 ±1 PPL margin 的 TOST，h=16 vs h=32 仍未通过（p=0.237）。

### 中文 HTML 论文稿：✅ 已按正式论文结构重写

- `docs/paper.html` 现为中文单稿，删除原先英文稿和项目汇报式结构，正文顺序为摘要、引言、结果、讨论、方法、附录和参考文献。
- 主线改为：InnerNet 先作为可学习二元结构探针，在有效外围网络附近搜索局部算子；训练后读取二维表面，再把稳定结构提炼为固定算子。正文不再使用“我们不该怎么 claim”“证据等级”“论文主线”等内部汇报口吻。
- 神经科学动机已按原论文核对：两路输入类比基底树突与顶端树突，软 XOR 联系到人类皮层树突观察；正文同时说明 InnerNet 是多输入树突计算的抽象，不声称复刻完整生物神经元。
- 40 条件因果矩阵在结果中明确拆成：双线性宿主的 5 seeds × 2 初始化 × 2 训练方式，以及 SwiGLU 宿主的 5 seeds × 4 初始化，不再把“40 个条件”作为未解释的摘要术语。
- 页面保留 8 张核心图和必要表格，编辑提示仅放附录。已使用 humanizer 与 writing-style 规则清理汇报腔和模板化表述，并在 Safari 检查标题、摘要、结果表格、首图及 8/8 图片加载。
- 图 2b 的曲线长度已统一：原始 phase-1 协议中 2-arg/1-arg 为 200 epochs，ReLU 为 400 epochs；该图用于比较收敛速度，因此绘图脚本默认只显示共同的前 200 epochs，最终性能继续由表格报告。
- 原附录占位图已补成正式图：`fig_causal_matrix`、`fig_inner_hidden_tradeoff`、`fig_compute_cost_breakdown` 均由审计 JSON 直接生成，并已嵌入论文。h=32 缺少可比 wall-clock 的事实在图中明确标注；Poly3 统一标为当前未融合实现，不外推融合后的速度。

### Related work 与 Discussion：✅ 系统综述已完成

- 新增 `docs/literature_review.md`，核对 25 篇相关论文，覆盖可学习激活、自动算子搜索、可微架构搜索、门控与乘法、树突计算、symbolic regression 和发现后提炼。
- 必须正面承认的强先例包括 PANGAEA、EvoNorm、KAN 和 Cranmer et al.。因此不使用“首次做 activation discovery”或“首次先发现再提炼”的表述。
- 当前可守住的新意是：共享二元局部算子、40 条件宿主干预、capacity 与 optimization 分离，以及对提炼后精度和吞吐的实际测量。
- Discussion 已补入文献并强化主张：SwiGLU 是当前强基线，但任务与架构仍可能偏好其他局部交互；InnerNet 用于生成候选结构，部署阶段再进行公式约束、重训练和 fused implementation。
- HTML 正文中的 citation 编号现可点击跳到对应参考文献；25 条文献均附有稳定来源链接和一句与本文关系的说明。目标条目会高亮，页面也会在图片加载完成后校正跳转位置。

### P1 causal matrix v2：✅ 40/40 条件完成

旧矩阵因单个 job 重复训练 host、串行执行多个 init，出现 24h timeout；另有 8 个 job 落到 PyTorch 不支持的 RTX Pro 6000 节点。现已改成**共享 host checkpoint + probe 拆分 + 可续跑 + 结构化 `results.json`**，并用独立 worktree `/home/yizhouc3/xor-codex-audit` 保护 cluster 上有未提交改动的 `~/xor`。

| Job IDs | 阶段 | 数量 | 状态/约束 | 输出 |
|---------|------|------|-----------|------|
| **664213/231/219/189/192** | Bilinear host seeds 42–46 | 5 | 5 COMPLETED | `/user_data/yizhouc3/xor_causal_v2/hosts/bilinear_seed*.pth` |
| **664224/198/201/204/207** | SwiGLU host seeds 42–46 | 5 | 5 COMPLETED | `/user_data/yizhouc3/xor_causal_v2/hosts/swiglu_seed*.pth` |
| **664214/238/232/233/220/221/190/191/193/194** | Bilinear joint/frozen × random/multiply × 5 seeds | 10 | 8 COMPLETED / 2 TIMEOUT（joint s46、frozen s44） | `/user_data/yizhouc3/xor_causal_v2/probes/bilinear_*` |
| **664225/226/236/200/202/203/205/206/208/209** | SwiGLU joint × 4 init × 5 seeds（每 job 2 init） | 10 | 10 COMPLETED | `/user_data/yizhouc3/xor_causal_v2/probes/swiglu_*` |
| **677668/677669** | Bilinear joint s46 / frozen s44 完整重跑 | 2 | COMPLETED（5h38m / 5h14m） | `/user_data/yizhouc3/xor_causal_v2/probes/*_retry` |

提交清单：`/user_data/yizhouc3/xor_causal_v2/submitted_20260827.tsv`。代码提交：`e801536`（host cache/resume/JSON）+ `963ea13`（隔离 worktree 支持）+ `9f82434`（每-job HF cache）。预期在调度后约 12–24h 完成；实际 wall time 取决于兼容 GPU 排队。

Bark：原完成通知 **664237** 与补跑通知 **677677** 均已触发。当前 **20/20 probe results.json、40/40 条件完整**；结果、host/final checkpoints、`causal_matrix_summary.json` 和条件CSV已拉回。

启动异常与处置：首批 host 664180/183/186 在 L40S 上因共享 HuggingFace cache 的 NFS `Stale file handle` 失败；已在 `9f82434` 改为每-job `/tmp` cache。664195/664216、probe 664199 和 frozen probe 664215 在 Titan RTX 节点 `mind-1-24` 出现 CUDA illegal/misaligned address；664236 替代664199，**664238 替代664215**。两个 causal Slurm 脚本现默认排除已知故障节点 `mind-1-19-[1-2],mind-1-24`，失败 job 的依赖均已替换，不影响实验设计。

通用 `slurm_run*.sh` 也已支持 `XOR_CODE_DIR`/`XOR_RUN_DIR`、per-job HuggingFace cache 和故障节点排除；后续补 seed 可用隔离 worktree 的代码，同时复用 `~/xor/exp` 中已有阶段 checkpoint。

### Critical CNN seed 补齐：✅ 完成

| Job IDs | 实验 | Seeds | 状态 | 续跑位置 |
|---------|------|-------|------|----------|
| **664241/664242 → 677670/677671** | CNN SVHN 2-arg | 44/45 | ✅ COMPLETED；5-seed总结果 **94.78±0.61%** | `~/xor/exp/cnn_svhn_2arg_*` |
| **664243–664246 → 677672–677675** | CNN FashionMNIST 1-arg | 42–45 | ✅ COMPLETED；5-seed总结果 **91.36±0.47%** | `~/xor/exp/cnn_fmnist_1arg_*` |
| **664254–664258** | CNN CIFAR-10 PReLU+LN | 1234/42–45 | ✅ COMPLETED：**76.76±0.22%** | `~/xor/exp/cnn_cifar_prelu_ln_*` |
| **664259–664263** | CNN CIFAR-10 Swish+LN | 1234/42–45 | ✅ COMPLETED：**75.14±0.25%** | `~/xor/exp/cnn_cifar_swish_ln_*` |

提交清单：`/user_data/yizhouc3/xor_cnn_seed_completion_20260827.tsv` 与 `/user_data/yizhouc3/xor_m6_baselines_20260827.tsv`。旧 CNN 目录错误地保留 `PRETRAIN_DONE`、但 checkpoint 已不存在；标记可恢复地改名后从 pretrain 重跑成功。完成通知 **677676** 已触发；6个结果目录及checkpoints已拉回（排除每个1.8–3.1GB的`in2cells.p`中间缓存）。

### 当前验证：cluster-only

- **664267**：❌ FAILED（4秒），尝试在 CPU 分区运行完整 pytest；原因是 cluster conda `xor` 环境未安装 pytest，未进入测试执行。
- **664268**：✅ COMPLETED（36秒），CPU 分区的 `run.py --validate` 已确认两份 M6 配置均可构建并完成一次前向；PReLU/Swish 参数量分别为 125,226 / 125,222。

### 上一轮（2026-07-26）已终止

| Job | 实验 | 状态 | 目的 |
|-----|------|------|------|
| 613846–613855 | `SeqMinGatedRNN` seeds 42–51 | 8 success / 1 NaN / 1 infra OOM | Seeds 42/44–50 完成；seed 51 ep17 NaN；seed 43 节点无 GPU后 host-memory OOM。成功结果 98.44±0.22%（popSD）。inner1/2 gate R²=0.245±0.223 / 0.447±0.263，约束未改善机制可辨识性。 |
| 613861–613870 | Bilinear causal matrix | 5 completed / 2 timeout / 3 incompatible-GPU failures | Joint seeds 42/43/45/46 完成并保持 `a*b`；joint seed44 timeout。Frozen seed42完成、seed43完成 random 后 timeout；seeds44–46落到 RTX Pro 6000，CUDA build不支持。部分结果已拉回。 |
| 613871–613875 | SwiGLU cross-init×cross-seed | 5 incompatible-GPU failures | 全部落到 RTX Pro 6000 (`mind-1-19`)，启动时 `no kernel image`；没有训练结果。需要在 L40S/兼容GPU重跑。 |
| 613857–613859 | 旧 Bilinear probe | CANCELLED by user | 约29分钟时被取消，未进入 InnerNet probe；已被 causal matrix 取代。 |

### 已终止（原 2026-06-27 提交的 job，终态已核实）

| Job ID | 实验 | 配置 | 终态 |
|--------|------|------|------|
| 547111 | **P1 部署段 — FFN deploy（case 1，主打速度）** | `deploy_distilled.py`，4 op (gelu/swiglu/innernet/distilled-poly3)，WikiText-2 d=128 d_ff=512 4层 20ep×5seeds，全部同一 GPU 测吞吐 | ❌ **TIMEOUT**（跑满 2 天被砍；`deploy_ffn_d128/results.json` innernet 仅 4 seed、distilled 空——部署闭环非投稿前置，不重跑） |
| 547112 | **P1 部署段 — CNN deploy（case 2，主打非-SwiGLU 新算子）** | `deploy_distilled_cnn.py`，4 op (relu/swiglu/innernet/distilled-poly3)，CIFAR-10 100ep×5seeds | ✅ COMPLETED (10h)；`deploy_cnn_cifar10/results.json`：InnerNet 84.6–85.7% vs ReLU/SwiGLU ~80%，distilled 81% 且快 3× |
| 547208 | **P2 — Plan B 稳定性诊断（5ep 快测）** | `seq_mnist_gated_diag.yaml`：全叠加稳定手段（ortho + warmup3 + cell_tanh + clip0.25），只 5ep×5seeds 快看 NaN 模式 | ✅ COMPLETED (6h) |
| 547209 | bark 通知 | afterany 依赖 547111/112/208，cluster 自己 curl Bark | ✅ COMPLETED |

**时间估算**：FFN deploy ~1.5 天（4min/epoch×400，innernet 更慢）；CNN deploy ~十几小时；P2 RNN 极慢（~18min/epoch，784 步 BPTT），诊断 ~7h，若过则全跑 150ep×5seeds ~一周。

**P2 进展**：第 2 轮（ortho+warmup，job 547114 已取消）**回归了**——seed 42（原本最稳）在 ep1 NaN，seed 43 却正常。本地复现确认 **init 时前向不 NaN**（所有 seed max|out|≈0.06-0.2），所以 **NaN 是训练中（ep1 内）的不稳定，不是初始化前向问题，也不是纯梯度爆炸**（warmup lr≈0 仍炸）。**第 3 轮诊断 547208 结果已拉回本地（`exp/seq_mnist_gated_diag_20260627_171855_d46bf25c/results.p`）：全叠加稳定手段（ortho+warmup3+cell_tanh+clip0.25）后仍 2/5 NaN——seed 42 ep4 炸、seed 46 ep1 炸；43/44/45 正常（5ep 快测只到 0.56/0.65/0.67，未收敛）。结论：稳定性仍是未解问题，全叠加也没根治。**

**部署分析（`results/audit/deploy_analysis.json`）**：
- CNN 5 seeds：InnerNet **84.95±0.57%**、distilled poly3 **81.32±0.32%**、SwiGLU **79.97±0.37%**、ReLU **79.93±0.17%**（sample SD）。distilled 比 InnerNet 低 **3.63 points**（paired-t p=0.00015），但仍比 ReLU/SwiGLU 高 1.39/1.35 points（p=0.0010/0.0046）。
- CNN 吞吐：InnerNet 1,622 img/s；distilled 4,345（**2.68×** InnerNet）；SwiGLU 10,680（6.59×）；ReLU 15,059（9.29×）。Distilled 与 SwiGLU 参数相同（658,570），InnerNet只多129参数；瓶颈是逐元素小 MLP 的执行成本，不是参数量。
- FFN deploy 不完整：InnerNet 4/5、distilled 0/5。已完成分支中 InnerNet约99.6k tok/s，SwiGLU约600.1k（**6.03×**），GELU约677.9k（6.81×）。不能对 distilled FFN 质量/速度作结论。
- 结论：CNN 闭式蒸馏追回部分速度并保留相对 fixed baselines 的优势，但没有保持完整 InnerNet 精度，且手写 poly3 仍比 SwiGLU慢2.46×；因此部署闭环是有限正面结果，不是论文主 claim。

### 已完成

上一批 3 个 Plan B 稳定性实验（510929/510930/510931）已于 6-06~6-12 全部跑完 5 seeds（见下方稳定性表，3 修复全失败）。

### Plan B 稳定性实验结果 — 3 种 NaN 修复全部失败 ❌

| Job ID | 变体 | 改动 | 成功 seeds | NaN seeds | 结果 |
|--------|------|------|-----------|-----------|------|
| 510929 | clip | lr 5e-4 + grad_clip 0.25 | 42/43/45 (~97.6–98.1%) | **44, 46** | 仍 2/5 NaN |
| 510930 | tanh | cell update 加 tanh 约束 | 42/43/46 (~97.5–98.2%) | **44, 45** | 仍 2/5 NaN |
| 510931 | all | tanh + lr 5e-4 + clip 0.25 | 42/43/45 (~97.9–98.2%) | **44, 46** | 仍 2/5 NaN |

**关键发现**：三种修复都没解决 NaN，全部稳定 2/5 seeds 炸。⭐ **seed 44 在三个变体里全炸** → NaN 不是来自"加法 cell `c_t=c_prev+update` 在 784 步无界增长"假设（否则 tanh-bounded 应该能救），而更像是**初始化 / 特定 seed 敏感**问题，且第 1 个 epoch 就炸。下一步方向：lr warmup / 重新初始化（换 init scheme 或 init scale）/ 跳过坏 seed。成功 seeds 性能仍 ~98%，逼近 GRU。

### Sequential MNIST 结果

| 模型 | 参数 | Best Acc | Seeds | 说明 |
|------|------|----------|-------|------|
| SeqRNN (tanh) | 18K | **11.36% ± 0.02%** | 5/5 ✅ | 随机水平 |
| SeqLSTM | 68K | **77.03% ± 15.66%** | 5/5 ✅ | 不稳定（49%~94%） |
| SeqGRU | 52K | **98.72% ± 0.14%** | 5/5 ✅ | 最强最稳 |
| SeqInnerNetRNN (Plan A) | 19K | **11.04% ± 0.62%** | 5/5 ✅ | 失败，和 RNN 一样 |
| Plan B (50ep) | 37K | 成功 seeds ~97.75% | 3/5 ✅, 2 NaN | 接近 GRU，参数少 46% |
| **Plan B (150ep)** | 37K | **成功 seeds ~98.36%**（98.42/98.15/98.51） | 3/5 ✅, 2 NaN | **逼近 GRU 98.72%**，但仍 2 NaN |
| Plan B + clip | 37K | 成功 seeds ~97.6–98.1% | 3/5 ✅, 2 NaN | NaN 未解决 |
| Plan B + tanh-bounded | 37K | 成功 seeds ~97.5–98.2% | 3/5 ✅, 2 NaN | NaN 未解决 |
| Plan B + all | 37K | 成功 seeds ~97.9–98.2% | 3/5 ✅, 2 NaN | NaN 未解决 |
| **SeqMinGatedRNN（无 `W_c`）** | **21K** | **98.44±0.22%** | **8/9实际训练成功，1 NaN；另1 infra OOM** | 功能稳定性提高，gate表面仍不可辨识 |

**关键发现**：Plan A（单InnerNet替换tanh）完全失败。Plan B证明加法记忆+可学二元交互在功能上足以解决任务；约束版本进一步以21K参数在8/9实际训练seed达到98.44%。但跨seed表面分析仍不支持单个InnerNet收敛为标准gate，说明性能发现与机制可辨识性必须分开。

### 其他最近完成

| 实验 | 结果 |
|------|------|
| **RNN PTB 2-arg** ✅ | Test PPL≈169，输 tanh baseline (PPL≈140) |
| **RNN PTB 1-arg** ✅ | Test PPL≈179，输 tanh baseline |
| **ivs_d128** ✅ | SwiGLU 77.38±0.54 vs Frozen InnerNet **77.38±0.51**；均值报告到两位小数相同，未做统计等价性检验 |
| **mult_init** ✅ | d=64 持平, d=128 -0.24, PTB -1.08, **MLM -3.16**（5 seeds） |
| **GPT v4** ⚠️ 未补齐，当前未运行 | 3/5 seeds 完成（77.20, 75.69, 75.83 → 均值 ~76.2），时间到 |
| **free_init_v2** ⚠️ 未补齐，当前未运行 | Wiki 3/3 seeds ✅（4 种初始化收敛到 ~71.7-72.6 vs SwiGLU ~77.3），MLM 2/3 seeds |
| **scratch_init** ⚠️ 未补齐，当前未运行 | 2.5/5 seeds。SwiGLU 一致赢：76.6/76.9 > Random 78.1/78.0 > Gaussian 78.1/78.3 > Multiply 80.2/79.2 |

---

## TODO — 按优先级

### Tolias cells-and-networks 后续路线

| 阶段 | 项目 | 状态 | 目标与边界 |
|---|---|---|---|
| **A** | **公开 MICrONS pilot** | 待用户决定是否启动，当前未运行 | 构造 `(pre1, pre2 -> post)` triplets，按 same-branch、compartment、cell type 和 functional similarity 分组，比较观察性 operator prediction。只报告预测关系，不作因果或 XOR 机制结论。 |
| **B** | **Tolias lab 新干预实验** | TODO | 对两路输入进行正交干预，配合 whole-cell 或树突记录，并在同一细胞上闭环验证候选二维算子。 |
| **C** | **Connectome + activity 长期计划** | TODO | 联合多细胞活动、干预、细胞类型、树突区室和同组织 connectome，研究结构与网络状态条件化的局部计算。 |

### 🔴🔴 论文主线与审计状态（2026-07-26 更新）

| # | 项目 | 状态 | 说明 |
|---|------|------|------|
| **P1** | **表面定量提炼** | ✅ 40/40 条件完成 | Bilinear host下joint/frozen × random/multiply共20/20条件全部判为multiply（mult R²=0.9976–0.9993）；SwiGLU host下4 init ×5 seeds共20/20全部判为SwiGLU（R²=0.9853–0.9912）。最终算子由host/optimization basin决定，不存在network-independent SwiGLU attractor。 |
| **P2** | **Seq-MNIST 功能与稳定性边界** | ✅ 约束实验完成 | 去掉 `W_c` 后 8/9 实际训练成功，98.44±0.22%，1 NaN（另 1 infra OOM），参数从37K降至21K。inner2 gate R² 0.447±0.263，与旧设计约0.43±0.31相同：功能结果增强，机制仍不可辨识。 |
| **P3** | **结果审计与统计严谨性** | ✅ 工具链与新结果索引完成 | canonical manifest现含510 experiments、1708 metric rows、441 raw-verified、69 incomplete、306 reportable groups、0 seed冲突；共有32项预注册核心比较，RESULTS_CN/EN 的76个已注册 headline cells 与manifest **76/76一致**。 |

### 🔴 Critical

| # | 项目 | 状态 |
|---|------|------|
| C1 | 补齐 5 seeds | ✅ FMNIST 2arg 90.91±0.29%；SVHN 2arg 94.78±0.61%，均5/5。SVHN seed45=93.57%是低值，导致原3-seed 95.02%均值下修。 |
| C2 | CNN 参数公平对比 | ✅ ReLU matched 70.67% vs InnerNet 78.29% (同 127K) |
| C3 | AE 参数匹配 | ✅ ReLU matched 0.0059 vs InnerNet 0.0039 (同 ~660K) |
| C4 | 1-arg 系统对比 | ✅ SVHN 1arg 95.16±0.23%，FMNIST 1arg 91.36±0.47%，均5/5。1-arg在两项均值上高于2-arg；SVHN差异p=0.374，FMNIST paired-t p=0.0504。 |
| C5 | ReLU+LN ablation | ✅ 4 数据集完成 |
| M1 | 训练曲线 | ✅ `results/figures/fig_training_curves.{png,pdf}`；4-panel mean±sample-SD 图已生成，并排除同名的旧 MLP-MNIST width-64 baseline，使用参数匹配 width-112 版本 |

### 🔴 Urgent

| # | 项目 | 状态 |
|---|------|------|
| U1 | CNN 60% params representation 分析 | 搁置 |
| U2 | 主流 CNN (aug fix 后重跑) | ✅ ResNet 73.51%, VGG 68.69%, WRN 74.80% — 合理 baseline。ResNet InnerNet 71.72% (n=4, 1 outlier) |
| U3 | SwiGLU CNN 图像 | ✅ CIFAR-10: SwiGLU 79.79% > InnerNet 78.57%. CIFAR-100: InnerNet 53.74% > SwiGLU 46.48% |
| U4 | LSTM 消融 (2×2) | ✅ 全部完成。canonical audit 主比较为 Semantic unbnd **103.28±0.62** vs Standard **104.34±0.60**，按每 seed 最低验证 PPL 汇总。Classic unbnd 99.33、Classic bnd 101.76、Semantic bnd 105.59 来自旧消融汇总，未混入论文主比较，后续如需引用应先按相同口径重审 |
| U5 | SiLU-InnerNet Transformer | ✅ PTB 208.43, WikiText-2 94.90。SiLU 和 ReLU InnerNet 差不多 |
| U6 | InnerGate（备选，如 SiLU 不行）| TODO | `b × sigmoid(InnerNet(a,b))`：b 保留直达通路 + gate 双向感知。上限最高但有点"作弊"（结构太接近 SwiGLU） |
| U7 | 训练阶段消融 | ✅ 4/4 完成 | AE/ResNet/MLP: e2e ≈ 3-phase。CNN e2e 77.35% vs 3-phase 78.57% 稍差 -1.2%。pretrain 不是必须的 |
| U8 | ResNet InnerNet 训练不稳定 | ⏳ 5 seeds 完成，seed 44=59.43% outlier。n=4 均值 71.72±0.52 vs ReLU 73.51±0.18。需要 lr warmup 或更低 lr |
| U9 | Small CNN CIFAR-100 参数不公平 | TODO | SwiGLU 46.48% 远超 InnerNet 34.65%/ReLU 29.70%。SwiGLU 训练 400ep 不分阶段 vs InnerNet 3-phase。需要公平对比（同 epoch 或 end-to-end InnerNet） |
| U10 | LSTM PTB vs WikiText 结论不一致 | TODO | WikiText: classic>semantic。PTB: semantic>classic。需要解释或更多数据集验证 |
| U11 | VGG-16 SwiGLU | ❌ lr=0.01+grad_clip 仍 1% 准确率。SwiGLU 与 VGG 深层 conv+SGD 不兼容，记为负面结果 |
| U12 | GPT Transformer 2arg 卡死 | ✅ 被 U13/GPT v4 取代 |
| U13 | Transformer 全规模 SwiGLU 对比 | ⏳ d=64/128/192/PTB ✅。GPT d=256: GELU ~72.6 > SwiGLU ~74.5 > InnerNet ~76.2（3/5 seeds, 时间到）。大模型从头训 InnerNet 反转为劣势 |
| U14 | LSTM 2×2 消融多数据集 | ⏳ PTB ✅。Wiki-103/CNN-DM 时间到未完成，搁置 |
| U15 | RL 加 seeds + 只报 PPO | ✅ 已按30-seed原始曲线纠正 | LunarLander 最后20个评估点均值：InnerNet 98.8±94.7 vs ReLU 101.3±57.8（paired-t p=0.897，持平），两者均显著优于 SwiGLU -210.4±84.0。旧187.6/158.8/-249.7只是各自最后一个 seed 的日志值，已撤回。 |
| U16 | Masked LM（类 BERT） | ✅ SwiGLU 93.83, GELU 101.39, InnerNet 124.82（差）。warm-start 大幅赢 |
| U17 | Transformer Classic InnerNet FFN | ✅ Wiki 95.49 ≈ Semantic 95.26, PTB 208.81 ≈ Semantic 207.81。TF 上 Classic ≈ Semantic |
| U18 | d=64 InnerNet 学到了什么 | ✅ | post-sharing seed42 的 SwiGLU fit R²=0.977（mult R²=0.568，poly3 R²=0.995），主项 `0.321·SiLU(a)·b`；`fig_d64_swiglu_surface.{png,pdf}` 展示 learned / fitted / residual |
| U19 | ResNet/WRN 只换内部 ReLU | ✅ **有效果** | C100+aug **74.97%** vs ReLU 73.51% (+1.5%), C10 **87.7%** vs 86.33% (+1.4%, 2/5 done) |
| U21 | InnerNet vs SwiGLU 对比 | ✅ 11/11 完成 | **10/11 赢或持平，LSTM 唯一输**。CNN +2.46%, MLM -16.18, PTB -1.04, GPT/ViT/d=256/AE 持平。LSTM 输 (105.79 vs 104.71) |
| U22 | AE warm-start | ✅ | 持平 (0.01206 vs 0.01211) |
| U23 | CNN warm-start | ✅ | **InnerNet +2.46%** |
| U24 | LSTM warm-start | ✅ **InnerNet 输** | SwiGLU 104.71 vs InnerNet 105.79。LSTM 唯一 warm-start InnerNet 输的 |
| U25 | TF d=192 warm-start | ⏳ 3/3 赢（未完成 5 seeds），搁置 |
| U26 | GPT warm-start | ✅ | 持平 (2赢2输1差不多，~73.1 vs ~73.2) |
| U27 | ViT warm-start | ✅ | 持平 (77.54 vs 77.59) |
| U28 | Mixer warm-start | ✅ | InnerNet 略好 (81.25 vs 81.13) |
| U29 | 可视化训练后 InnerNet 2D 函数 | ✅ | 4 任务对比完成。不同任务学到不同函数——d=64 接近 SwiGLU，MLM 偏离最大。偏离越大效果越好 |
| U30 | Scaling law 图 | ✅ | `fig_scaling_law.{png,pdf}` 已从 canonical post-sharing 数据自动生成：3.3%→1.6%→0.8%→1.7%，明确为正向但非单调，并标注 paired-t p 值 |
| U31 | 训练曲线 | ✅ | `fig_warmstart_curves.{png,pdf}`：5-seed warm-start fork 与 frozen-capacity 轨迹，mean±sample-SD；原始逐 epoch 数据来自 `exp/ivs_d128_v2/results.p` |
| U32 | 参数量和推理速度 | ✅ | `deploy_analysis.json`：CNN InnerNet只比SwiGLU多129参数但慢6.59×；distilled快2.68×但仍比SwiGLU慢2.46×。FFN InnerNet约比SwiGLU慢6.03×（4 seeds；distilled未跑到） |
| U33 | 提炼 InnerNet 为简单公式 | ✅ | d=128 poly3 R²=0.997；SwiGLU family R²=0.942。CNN poly3 R²=0.974、SwiGLU family R²=0.908。causal结果说明具体算子依赖host/basin，不能称普适SwiGLU吸引子 |
| U34 | Qwen2.5-0.5B finetune | ✅ **负面结果** | 3 seeds: InnerNet ~80% vs SwiGLU ~89%。替换瞬间崩到 52-66%，恢复不回来。大模型直接替换不可行 |
| U35 | InnerNet hidden dim 消融 | ✅ 完成 | h8/h16/h32/h64为96.17/95.76/95.26/95.09 PPL；Friedman p=0.392。h64无可测收益但耗时为h8的4.86×；不作严格等价 claim。 |
| U36 | Non-shared warm-start | ⏳ PTB ✅ MLM ✅ | PTB 5/5 赢, CNN +3.12%, **MLM non-shared 15.63 vs SwiGLU 18.91 (-3.28)**。Wiki d=128 不在当前队列，本地无最终原始结果，不再标记为运行中。 |
| U37 | Free-init (不同初始化) | ✅ Wiki 3/3, MLM 2/3 | Wiki: 4 种初始化全收敛到 ~71.7-72.6 vs SwiGLU ~77.3。MLM: random/multiply/swiglu_fitted/identity 都 ~15.7-16.1。**初始化不影响终点** |
| U38 | Multiply-init 多任务 | ✅ 5/5 seeds | d=64 持平, d=128 -0.24, PTB -1.08, **MLM MultInit 15.93±0.21 vs SwiGLU 19.09±0.27 (-16.6%)** |
| U39 | Scratch-init (从头训对比) | ⏳ 2.5/5 seeds | SwiGLU 一致赢所有 InnerNet 初始化。Seed 42: SwiGLU 76.6 > Gaussian 78.1 > Random 79.3 > Multiply 80.2 |
| U40 | RNN PTB 重跑 | ✅ | 2arg Test PPL≈169, 1arg PPL≈179, tanh PPL≈140。**InnerNet 输 tanh baseline 20-28%**。PTB 上 InnerNet 不好用 |
| U41 | Sequential MNIST（加法记忆 + InnerNet） | ✅ 约束实验完成 | Plan A 11.04%失败；原Plan B 3/5成功；约束版21K、8/9实际训练成功、98.44±0.22%。功能结果增强，但单个InnerNet gate表面仍不可辨识。 |
| U42 | Plan B 训练稳定性 | ✅ 诊断收口：全叠加仍 2/5 NaN | 前 3 个稳定性变体各 2/5 NaN。第 3 轮全叠加（ortho+warmup3+cell_tanh+clip0.25）诊断 547208 结果已拉回：seed 42 ep4 NaN、seed 46 ep1 NaN，43/44/45 正常。全叠加未根治，稳定性是已知边界。 |
| **U20** | **修复 InnerNet parameter sharing** | ✅ TF 全完成 | d=64 112.83, d=128 95.26, d=192 88.42, **d=256 84.62**, PTB 207.91。全部赢 GELU。ResNet full 持平, internal +1.5%。MLM 124.82 差 |

### 🟡 Major

| # | 项目 | 状态 |
|---|------|------|
| M2 | 2D 激活函数表面可视化 | ✅ `fig2_2d_activation_surfaces.{png,pdf}` 已改为真实 CNN checkpoint；移除原来手写的“learned”示意面，避免把合成函数误作实验结果 |
| M3 | CNN 小 scale 反转解释 | ✅ n=3 不支持稳定反转：paired差值 -11.04/+0.74/-0.10pp，均值-3.47pp但 p=0.457；由单个 seed1234 崩落驱动，按高方差边界报告，不归因于固定机制 |
| M4 | 回归 inconsistency 解释 | ✅ Housing width sweep 显示容量交叉：w32/64/120 改善5.6/1.6/4.7%，w256/512 反转为-2.2/-4.5%；n=3，仅w64/120 paired-t<0.05，解释为小模型 inductive-bias 收益随容量消失，不作普适回归增益 claim |
| M5 | RL inconsistency | ✅ 已统一指标并降级 | 全部按每 seed 最后20个 recorded eval 的均值汇总；Acrobot InnerNet 显著优于 ReLU，LunarLander 与 ReLU 持平且方差很大，RL 仅作扩展证据 |
| M6 | PReLU/Swish baseline 对比 | ✅ 完成（各5 seeds） | CIFAR-10 CNN+LN：PReLU **76.76±0.22%**，Swish **75.14±0.25%**；均低于 InnerNet 78.57±0.74%，PReLU高于ReLU+LN 75.14±0.34%。原始结果/checkpoints已拉回 `exp/cnn_cifar_{prelu,swish}_ln_*`。 |

### 🟢 Minor

| # | 项目 | 状态 |
|---|------|------|
| m1 | ResNet baseline 提升 | 被 U2 覆盖 |
| m2 | 论文原始数字复现对比表 | ✅ 完成 | Figure 4d仅有曲线，已按约0.5pp精度图读并与canonical 5-seed结果对照：MLP-MNIST、MLP-CIFAR、CNN-MNIST基本复现；CNN-CIFAR仅方向复现、绝对值低3.5–7.4pp。详见`docs/paper_results.md`。 |
| m3 | 更多 LM dataset | ✅ PTB 已完成 |
| m4 | 计算开销分析（FLOPs + wall-clock） | ✅ RTX 2080 Ti统一profile完成 | 相对SwiGLU，InnerNet主要算子FLOPs仅1.17×，但CNN/FFN推理慢17.33×/12.02×、训练慢7.63×/6.27×、峰值显存7.90×/6.43×。瓶颈是未融合逐元素小MLP而非参数量/FLOPs。 |
| m5 | 显著性检验 p-value | ✅ 32项预注册比较，paired/Welch t、Wilcoxon/Mann–Whitney、bootstrap CI 与效应量均自动生成 |
| 24 | 参数效率出图 | ✅ `fig_parameter_efficiency.{png,pdf}`；模型实测参数量 + canonical 5-seed CIFAR-10准确率，InnerNet w128 415,051参数与ReLU w256 920,842参数表现相当，少54.9% |

---

## 最新确认结果

### CNN 图像分类（完整 ablation）
| Dataset | 2-arg | 1-arg | ReLU | ReLU+LN | ReLU matched | Gain |
|---------|-------|-------|------|---------|-------------|------|
| MNIST | 99.41±0.04 | 99.42±0.06 | 99.02±0.03 | 99.18±0.02 | — | +0.39 |
| CIFAR-10 | 78.57±0.74 | 81.02±1.02 | 73.99±0.49 | 75.14±0.34 | 70.67±0.43 | +4.58 |
| FashionMNIST | 90.91±0.29 | 91.36±0.47 | 89.34±0.13 | 89.34±0.16 | — | +1.57 |
| SVHN | 94.78±0.61 | 95.16±0.23 | 92.55±0.19 | 92.82±0.09 | — | +2.23 |
| CIFAR-100 big | 53.74±0.88 | — | 50.00±0.83 | — | — | +3.74 |

### Transformer LM (PPL↓)
| 配置 | InnerNet | Baseline | 差异 |
|------|----------|----------|------|
| d=64 | **112.83** | 116.63 | -3.3% |
| d=128 | **95.26** | 96.82 (GELU) | -1.6% |
| d=192 | **88.42** | 89.11 | -0.8% |
| d=256 | **84.62** | 86.05 | -1.7% |
| PTB d=128 | **207.81** | 212.28 | -2.1% |
| GPT d=256 | **~76.2** (3/5 seeds) | 72.54 (GELU) | **+5.0% 输** |

### LSTM 消融 (WikiText-2) ✅
| 变体 | Best PPL | Last PPL |
|------|---------|----------|
| Classic（相邻配对） | 99.33（旧汇总，未纳入当前 canonical audit） | 101.72±0.99 |
| Semantic（x vs h） | 103.28±0.62 | 105.30±0.31 |
| Standard (baseline) | 104.34±0.60 | 108.39±0.75 |

*Semantic 与 Standard 的 Best PPL 先取每个 seed 在记录期内的最低验证困惑度，再报告跨 seed 均值和 population SD。Classic 的 99.33 沿用旧汇总，不能与前两项作同口径统计比较。Bounded (tanh) 变体已测试并归档，加 tanh 约束一致更差。*

### 其他已确认结果
- AE: MNIST -42.8%, FashionMNIST -11.1%, CIFAR-10 -25.4%
- Housing 回归: -5% MSE
- Big MLP MNIST: +0.46%
- PPO Acrobot: 最后20个评估点均值 -90.1 vs ReLU -111.8（+21.7 return points，paired-t p=0.0036）
- 参数效率: MLP w=128 ≈ ReLU w=256 (55% savings)
- ResNet: InnerNet ≈ ReLU (skip connection 消除优势)

---

## 不再追踪（已归档至 `archive/`）

| 实验 | 原因 | 归档位置 |
|------|------|---------|
| MLP CIFAR-100 (16%) | baseline 太低 | archive/configs/, archive/exp/ |
| Speech Commands MLP (16%) | MLP 不适合音频 | archive/configs/, archive/exp/ |
| ECG200 (82%, std=5.8) | 数据集太小 | archive/configs/, archive/exp/ |
| STL-10 (57% vs 59%) | InnerNet 输 | archive/configs/, archive/exp/ |
| 文本分类 SST-2/AG News/Wine/Adult | 稀疏特征不适合 | archive/configs/, archive/exp/ |
| DQN RL (全部) | 改用 PPO | archive/models/dqn.py, archive/runners/rl_runner.py |
| Transformer attention 替换 | +6.6% PPL，失败 | archive/configs/ |
| 旧版小 CNN CIFAR-100 | 被 big 版本取代 | archive/configs/, archive/exp/ |
| PPO MountainCar (-200) | 全部失败 | 仍在 exp/（PPO 本身不归档） |
| LSTM Bounded (tanh) 变体 | 加 tanh 一致更差 | archive/configs/ |
| Cora / S4/Mamba | 改动太大 | 未实现 |
