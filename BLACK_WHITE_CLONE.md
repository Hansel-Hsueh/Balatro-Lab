# 黑色牌组白注：轨迹老师

学生训练入口现已提供：[C 架构完整轨迹行为克隆](BEHAVIOR_CLONE.md)，260,166 参数、无排序头，只监督实际 `action`。下面的成绩仍是各版老师的成绩，不是新学生的胜率。

**目前已达标的是迁移老师（不是下面的 v2）：370/512 = 72.27%，全量重放通过。** 策略入口 `bw60_transfer.py`，验收和轨迹见 `runs/black-white-goal60/certified-transfer-02/`；复验方法及两次中断说明见 `runs/black-white-goal60/progress.md`。该老师使用上游 namecallfilter/antezero v0.2.0 的公开权重；上游源码与 MIT 许可证位于 `.runtime/antezero/antezero-0.2.0/`。

## v2：商店应急采购与弃牌比较

`black_white_teacher_v2.py` 评估阵容、现金和成长，并在眼下的 Boss 目标超出阵容估分时更重视立即加分；`black_white_round_v2.py` 使用公开余牌独立采样，比较弃牌与出牌。`black_white_collect.py` 新增 `--teacher v2`，默认仍是 v1；两版共用候选、终局裁判和逐步重放格式。

冻结后在 `BW2-paired-final-A` 的 512 个新种子上，v1 为 73 胜，v2 为 145 胜（28.32%，95% Wilson 区间 24.59%–32.37%），未达到 30% 点估计目标。v2 独赢 106 局，v1 独赢 34 局。8 进程含压缩写盘分别为 12.40 / 4.80 局每秒。v2 的 84,208 步已全部用新游戏实例重放核对。`runs/black-white-v2/paired.json` 为配对统计，两份正式报告在同级 `final-v1/` 和 `final-v2/`。勿将正式面板用于训练或选模。

生成新的 v2 教学批次示例：`.\.venv\Scripts\python black_white_collect.py runs/black-white-v2/train-01 --teacher v2 --panel BW2-train-01 --games 512 --workers 8`。

## v1 基线

`black_white_teacher.py` 是手写策略，不加载模型。输入是 `player_observation.project` 输出的玩家视图。在可见牌面估分；有公开余牌计数时用独立战术推演比较打/弃。商店用固定的对子、两对、同花、顺子、葫芦样例估计阵容边际收益，另计成长、经济、现金与槽位。这是近似策略，不是完整计分器或全局最优规划。

- 独立评估 `runs/black-white-v1/heldout-A/`：81/512 胜（15.82%，Wilson 95%：12.92%–19.23%）。8 进程从开局到压缩轨迹写盘 34.57 秒，14.81 局/秒。逐局分数、终局证据及失败底注见 `report.json`。`replay.json`：512 局 / 69,855 步使用新引擎实例全部核对。不要将这批评估种子加入训练库。
- 每个种子一份 gzip JSONL。普通行含决策前 `view`、`action`、候选数 `count`、零基索引 `choice`；末行 `end` 储存独立的结果，不是学生输入。用 `black_white_collect.choices(view)` 重建当时的**公开候选**，并非引擎内部合法性掩码；记录的动作已成功执行。若学生使用不同的候选顺序，应按 `action` 重新映射，不要沿用索引。输入使用工作台编码器，不输入轨迹文件名、seed 或终局证据。
- 新采集示例：`.\.venv\Scripts\python black_white_collect.py runs/black-white-v1/train-01 --panel train-01 --games 512 --workers 8`。输出目录必须尚不存在；不同批次用不同的 `--panel`，否则会重复开局。`plan.json` 记录实际种子与源码指纹。
- 复核现有轨迹：`.\.venv\Scripts\python black_white_collect.py runs/black-white-v1/heldout-A --replay --workers 8`。重放不调用老师，逐步比对公开视图、选择和终局，只重放文件中已执行的动作。
