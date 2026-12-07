# 完整轨迹行为克隆：C 架构

`behavior-clone/1` 是从本地随机权重开始的动作模型，默认 **3 层 / 4 头 / 64 维，260,166 个参数**。没有手牌排序头，也不会在提交一个动作之前隐式重排手牌。旧模型、旧检查点指纹及原工作台默认结构保持兼容。

## 模型

公开实体输入沿用 `player_observation.tokens()`。每个决策只编码一次状态；一个 batch 中的不同状态分别 padding，并在每层注意力中屏蔽 padding。

| 部件 | 结构 | 参数 |
|---|---|---:|
| 实体/字段/数值/动作输入 | 64 维，沿用现有公开字段 | 40,896 |
| 共享编码器 | 3 层 Pre-LN Transformer，4 头，FFN 128，GELU | 100,416 |
| 编码器输出归一化 | LayerNorm 64 | 128 |
| 出牌头 | 583 → 64 → 1 | 37,441 |
| 弃牌头 | 553 → 64 → 1 | 35,521 |
| 其他动作头 | 449 → 64 → 1 | 28,865 |
| 类别 gate | 260 → 64 → 3 | 16,899 |
| **合计** | **无排序头** | **260,166** |

出牌与弃牌保留五个有序目标槽，并添加该候选的留手摘要与数量。出牌复用 `PublicHints.play_panel()` 的牌型和公开基础量；弃牌复用 39 维公开计数/补牌特征。它们不是最终得分或未来抽牌结果。Gate 读取 board、三个类别的候选隐藏摘要以及剩余目标、出牌次数、弃牌次数、资金。整个动作监督图可以反向传播到共享编码器。

## 标签就是实际执行的动作

输入是每一步执行前的 `view`，唯一训练标签是该步 `action`。不需要教师 logits、概率、分布或搜索分数，不做 KL 蒸馏。

`bc_data.decision()` 在 `player_actions.behavior_choices(view)` 中按 `Move.engine()` 的动作语义重新找到标签。旧 `choice`/`count` 是采集时的索引记录，不决定学生标签；即使候选顺序改变，也不能把旧索引当成当前索引。

损失是一次普通的硬标签交叉熵：

```python
logits = model.forward_batch(views, candidates)
loss = mean(cross_entropy(state_logits, actual_action_index))
```

模型内部仍有类别 gate 和类别内评分；`joint_logits()` 给出其联合分布，因此一个实际动作标签就足够监督全部相关分支。这里归一化的是学生自己的输出，不是教师分布。

采集器、BC 解析器与新模型运行器共用候选契约：小丑独立交换仅在 SHOP 提供，没有隐式手牌排序。实际提交被引擎拒绝后，只删除该动作，再根据剩余候选重新计算 gate；不查询引擎的隐藏合法动作列表或假设分数。完整对局推理沿用工作台的类别优先贪心解码。

## 训练

使用已有隔离环境（Python 3.12、Jackdaw 1.2.0、PyTorch）。`jackdaw` 应使用本项目原环境或上游对应发布版本；PyPI 同名的另一个包不是 Balatro 引擎。

先用手写老师生成**新的训练种子**。例如 Windows：

```powershell
.\.venv\Scripts\python black_white_collect.py runs/bc-data/train-01 --teacher v2 --panel BW2-bc-train-01 --games 512 --workers 8
.\.venv\Scripts\python black_white_collect.py runs/bc-data/validation-01 --teacher v2 --panel BW2-bc-validation-01 --games 128 --workers 8
.\.venv\Scripts\python black_white_bc.py --train runs/bc-data/train-01 --validation runs/bc-data/validation-01 --output runs/bc-c-01 --epochs 10 --batch-size 16 --threads 1
```

WSL/Linux 使用安装了对应依赖的 `python` 执行相同脚本。教师原生扩展仍需原项目对应平台的环境；BC 训练器本身不导入教师或其原生扩展。

也可以只传 `--train`，默认按完整对局 seed 确定性留出 10% 验证集，再展开决策。`--validation-fraction` 可调整比例。多个输入目录可以跟在 `--train` 后面；它们只扫描目录直接包含的 `.jsonl` / `.jsonl.gz`，不递归把整个 `runs/` 当成训练库。

数据会先检查完整终止记录、步数、终局证据和每个实际动作的可表示性。训练/验证不允许重复种子或混合牌组/注色。文件名、seed、终局结果和教师附带信息不进入模型；公开观察中的 `won` 也不进入编码器。

所有成功与失败的完整轨迹都可以参加训练。不按终局输赢过滤动作标签。只有单一候选的步骤仍保留在原轨迹，但没有可学习选择，不进入优化 batch。

### 输出与续跑

- `latest.json`：工作台可导入的模型检查点，`games/wins` 不把离线样本伪装成学生实战。
- `best-bc.json`：验证集动作 CE 最低的检查点，**不代表完整对局胜率最佳**。
- `manifest.json`：完整对局划分及文件摘要。
- `optimizer-*.npz`：无 pickle 的 AdamW 状态。先原子发布不可变状态文件，再提交引用它的 JSON 检查点。

输出目录首次训练必须不存在。续跑时重用原参数，并增加总 epoch 目标：

```powershell
.\.venv\Scripts\python black_white_bc.py --train runs/bc-data/train-01 --validation runs/bc-data/validation-01 --output runs/bc-c-01 --epochs 20 --batch-size 16 --threads 1 --resume
```

`--epochs 20` 表示累计完成 20 轮。续跑核对同一数据划分、文件摘要、训练设置、模型与优化器摘要，恢复到最近一个完整 epoch；中断的 epoch 会重新执行。模型若已在工作台经过强化学习，不再使用旧 BC 优化器续跑。

## 按完整对局胜率评估

```powershell
.\.venv\Scripts\python black_white_bc_eval.py --checkpoint runs/bc-c-01/latest.json --output runs/bc-c-eval-01 --panel bc-c-eval-01 --games 128 --workers 4
```

评估生成独立种子，拒绝与检查点记录的训练/验证种子重叠。工作台的固定 HOLDOUT 面板也使用同一重叠检查。也可用 `--seed-file` 传入 JSON 种子列表或含 `seeds` 的计划文件，便于不同模型做相同种子的配对比较。

输出 `plan.json`、逐局 `results.jsonl` 和 `report.json`。只有通过底注 8 Boss 的严格终局证据才计胜；报告包含 Wilson 区间。发生引擎错误、超过步数上限或终局证据不一致时，整次报告标为无效，胜率为 null，进程非零退出；不会丢掉错误局后重新计算一个偏高胜率。

开发选模和最终验收应使用不同面板。仓库原有 `heldout-A`、`final-v1/final-v2`、`certified-transfer-02` 等正式验收轨迹继续作为留出数据，不能因为文件已经存在就加入 BC 训练。

## 工作台

在相同牌组/注色下，选择未使用的实验名，导入 `latest.json` 或 `best-bc.json`，即可验证、回放或显式开始后续 RL。导入不会自动训练。工作台识别新模型、显示参数量，并停用旧首盲预训练开关；随机初始化、改变结构、另存分支时保留 BC 架构类型。

完整轨迹 BC 使用上面的离线命令。工作台现有“训练”按钮仍是 RL，不会自动读取轨迹目录。硬动作克隆与后续 RL 的指标分别记录。

## 验证

```powershell
.\.venv\Scripts\python -m unittest -v test_bc_policy test_black_white_bc test_bc_integration test_player_input test_public_prior_fastpath
```

测试覆盖真实参数量、无排序头、padding、单状态/批量前向与梯度、硬动作标签重新映射、终止与种子隔离、检查点和 AdamW 恢复、运行器拒绝动作后的重算。新架构的胜率应通过正式训练及独立完整对局测量，不能用单元测试或离线命中率代替。

2026-12-07 的实现验证使用 Linux / Python 3.12 / PyTorch 2.10.0 CPU / Jackdaw 1.2.0：上述 35 项测试通过；另用新生成的完整游戏轨迹跑通两轮训练（包含一次恢复）与双进程独立评估。工作台测试覆盖 Python 状态转换，Windows 文件锁和进程启动未在此环境实机验证。既有 `test_parallel_minibatch_matches_single_process_minibatch_exactly` 在本环境的原 `main` 和新代码中均未通过逐位相等断言；此次没有修改它的判定标准。
