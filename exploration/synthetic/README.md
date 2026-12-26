# 压缩前，先让两路信号相遇吗？

在 Mind 从仓库根目录提交。Slurm 在脚本启动前打开日志，需先建目录：

```bash
mkdir -p exploration/runs/logs
sbatch exploration/pilot.sbatch synthetic --smoke
```

完整 pilot 去掉 `--smoke`。以下模块命令只在 Slurm 分配的计算节点上用 `xor` 环境执行。只需 PyTorch 和标准库，数据在内存生成，不下载文件。

```bash
python -m exploration.synthetic.pilot --out-dir exploration/runs/synthetic-smoke --smoke
python -m exploration.synthetic.pilot --out-dir exploration/runs/synthetic-pilot
```

统一脚本自动指定输出目录。手动调用模块时，目录可新建或已存在，须位于 `exploration/runs/` 内。若已有 `raw.json`、`grouped.json` 或 `checkpoints/`，请换目录。

建议 1 个 CPU 核、4 GB 内存，无需 GPU。smoke 预留 2 分钟，完整 pilot 预留 10 分钟，均未经实测。

## 四个样本算一组

两路各有 12 个数，从 $[-1,1]$ 独立均匀采样。按前后半段和奇偶位置交叉划分，得到 4 个各含 3 个位置的小组。每个小组独立随机交换两个位置，保留第三个，合成两路共用的置换 $P$。因此按半段或奇偶分组时，两路各自的组内取值都不变。每组反事实样本包含 $(x,y)$、$(x,Py)$、$(Px,y)$、$(Px,Py)$。三项任务用同一批样本：

- `match`：若逐对绝对差 $|x_i-y_i|$ 的平均值小于 $2/3$，标签为 1。只保留换一路就翻转标签的组。每条完整的单路输入都对应一正一负，单看一路只能答对一半。
- `mixed`：将第二路后半段反号，后半段改用 $|x_i+y_i|$。这样每组的标签和离阈值的距离都不变，但前后两段的评分规则不同。
- `sum`：两路原始数值的总和大于零即为 1。交换不改标签，正负组数相等。这项对照不需要逐对计算。

训练、验证、测试用独立生成器，整组划分。程序逐路核对四个交叉小组内排序后的数值，检查标签平衡、标签是否按预期翻转，以及不同组之间是否有重复的单路输入（忽略顺序和符号）。结论只适用于筛选后的分布。

## 比较与判读

所有模型通过宽度 4 或 24 的瓶颈，再用同一结构的 32 单元 ReLU 分类头。宽度 24 时，`late` 的每路可保留全部 12 维，`dense` 的两层均为 24 维。宽通道不强制降维，但仍可能学到丢失信息的映射。

| 模型 | 到达瓶颈前的计算 | 参数量（4 / 24） |
|---|---|---:|
| `late` | 每路独立线性投影到半宽，再拼接 | 245 / 1145 |
| `dense` | 全连接 ReLU 网络，隐藏宽度 7 / 24，仅窄版与 shared 近似等参 | 400 / 2033 |
| `product` | 每对加一个固定乘积特征 | 341 / 1721 |
| `shared` | 每对加一个共享的双输入网络输出，隐藏宽度 16 | 405 / 1785 |
| `halves` / `interleaved` | 两个宽度 8 的网络，分别按前后半段或奇偶位置分组 | 405 / 1785 |

四种局部模型都保留两路原值，连同新增特征一起线性投影。先看局部模型与 `late` 的差距是否随通道加宽而缩小，再看 `sum` 是否也有同样差距。比较 `mixed` 与 `match` 中 `halves` 相对 `interleaved` 和 `shared` 的变化。`halves` 已知分组边界，不能据此声称网络自行发现了分组。等宽不等于等参数或等计算量。

## 结果

完整 pilot 用种子 1100、2200、3300，每次训练、验证、测试分别用 512、128、256 组。Adam 学习率 0.005，批量 128，训练 24 轮，共 108 个模型、41,472 次更新。smoke 独立用种子 100、16/8/8 组，每个模型更新一次，共 36 次，只检查流程。

`raw.json` 按种子记录配置、实际参数、验证集二元交叉熵最低的轮次和测试指标。`grouped.json` 给出各条件跨种子的均值和总体标准差。除交叉熵和准确率外，`block_accuracy` 要求整组全对，`flip_rate` 统计换一路后预测翻转的比例（配对任务目标为 1，求和为 0）。翻转率本身不说明方向正确。

复用 `checkpoints/*.pt` 时，用 `torch.load(path, map_location="cpu", weights_only=True)` 读取。按 `result` 中的 `kind` 和 `width` 构造本模块的 `Pilot(kind, width)`，加载 `state_dict` 后调用 `eval()`。输入形状为 `[batch, 2, 12]`，输出为未过 sigmoid 的分数。
