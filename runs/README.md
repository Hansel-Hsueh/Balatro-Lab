# runs 目录导航

**要找自己训练的模型，只进 [interactive-lab/player-attn-v1/](interactive-lab/player-attn-v1/)**。以下容量为本次整理时的文件大小（MiB）；训练中会变化。本次仅归档，不是释放空间。

| 顶层目录 | 约 MiB | 用途 |
|---|---:|---|
| [interactive-lab/](interactive-lab/) | 6.1 | 当前网页工作台。模型、训练记录、验证、回放及进程状态。 |
| [achievement-decks/](achievement-decks/) | 641.0 | 旧成就阶梯，按牌组和注色分组的训练/验收、原生胜场凭据和动作记录。总览和回放仍读取这里。 |
| [ladder-copy60/](ladder-copy60/) | 197.5 | 1 号档副本的历史阶梯挑战；包括 24/40 门槛相关实验、原生动作日志与胜场凭据。不是当前注意力模型，也不是 Steam 原档。 |
| [gold-collection/](gold-collection/) | 28.2 | 金注收集和专项策略实验，包含方格牌组的历史验收，部分摘要在工作台显示。 |
| [ladder/](ladder/) | 27.4 | 较早的等离子注色阶梯，分阶段保存开发对照、正式评测及选型结果。 |
| [achievement-training/](achievement-training/) | 23.6 | 旧成就路线的专项训练数据：蓝注开局、紫注偏好、商店样本、失败局面分析等。 |
| [az_formal_01/](az_formal_01/) | 20.2 | 历史等离子黑注 2,000 局正式评测：固定种子面板、分块结果、回放复核、摘要及源码快照。不是新训练的起点。 |
| [archive/](archive/) | 3.9 | 合并收纳早期对照、小规模验证、冒烟测试及对应的日志。详见下表。 |

**顶层独立文件**：`verify.json` 是历史原生续局/存档隔离验证报告，旧脚本会用它作前置检查；`metric_audit.json` 是早期判胜口径复核结果。两者均非模型。

## 日常使用

- 路径是 `interactive-lab/player-attn-v1/<牌组>/stake-<1–8>/exp-<实验名>/`。例如 `b_black/stake-1/exp-black1_2/` 即黑色牌组、白注、实验 black1_2。
- `latest.json` 用于续训；`best.json`（若存在）是验证最佳；`train-trace-*.json` 与 `validation.json` 是回放数据；个别槽的 `recovery/` 是故障恢复时保留的回退副本。
- `interactive-lab/neutral-v2/` 是上一代线性实验，当前只可能继承其同名槽的设置。服务器/训练的锁、日志、暂停标记和实时状态在 `interactive-lab/` 下，无需手工整理。换牌组接着练，在界面选「用此模型训练其他牌组」，不必手动复制文件。

## archive 中有什么

| 名称 | 内容 |
|---|---|
| `pilot_terminal/`、`pilot_boss/`、`pilot_both/` | 第一轮奖励配方对照，保留结果报告。 |
| `frontier_v2a/`、`frontier_v2b/` | 早期候选策略搜索的分轮结果、验证和留出评估。 |
| `plasma_strict01/` | 修正判胜后的等离子实验及评估记录。 |
| `az_val01_*/`、`az_val02_*/`、`az_val03_t2/` | 历史 AZ 验证面板和变体对照。 |
| `az_plasma_t1/`、`az_guarddev1/` | 历史专项训练及防守策略开发记录。 |
| `smoke/`、`az_smoke_work1/` | 最小流程冒烟测试。 |
| `*.log`、`*.err` | frontier_v2b 和 plasma_strict01 的 6 个旧运行日志/错误输出。 |

**旧路径对照**：上述 16 个目录与 6 个日志只在路径中多一层 `archive/`，内部文件未改写。历史报告、冻结源码或旧脚本里的 `runs/<旧名称>` 不会自动重定向。若要严格复现老目录布局，请在独立副本中把所需归档项移回 `runs/`；不建议在正在训练的工作区这样做。先前已清理的旧权重并未恢复。
