# 等离子逐注 · 60% 门槛 / 私人存档副本

每注的门槛是事先锁定候选后抽取的 **40 个新种子至少赢 24 局**。正式面板每个种子只有一局；真机可以在失败后正常开新局。按用户偏好，真机里程碑记录在持续使用的**真实个人 1 号档的独立副本**，不是强制全解锁档，也绝不冒充原目录的胜场。

| 注 | 正式模拟器 | 原生副本 | 状态 |
|---|---|---|---|
| 黑 | [26/40 = 65%](runs/ladder/blackL6gate08/summary.json) | [第 7 次赢；胜场 0 → 1](runs/ladder-copy60/black-native-win.json) | [冻结并 fork 到蓝](runs/ladder-copy60/black-frozen.json) |
| 蓝 | [18/40](runs/ladder-copy60/blue-gate-1/summary.json) → [22/40](runs/ladder-copy60/blue-portfolio-gate-2/summary.json) → [24/40](runs/ladder-copy60/blue-boss-shop-gate-3/summary.json) | [第 3 局获胜，胜场 0 → 1](runs/ladder-copy60/stake-5-native/receipt.json) | 已冻结并派生紫注 |
| 紫 | [开发 19/64，独立确认 24/80](runs/ladder-copy60/stake-6-selection/decision.json) | 尚无新增胜场 | 继续训练，尚未正式验收 |
| 橙、金 | 未开始 | 未开始 | 等待前一注完成 |

**黑注真实通关：** 原版游戏 1.0.1o-FULL，首局从原有底注 1 的 Continue 正常进入；以后仅在正常输局后点新局，未输入种子。七局分别在底注 5、5、5、4、6、4 落败，最后一局通过底注 8 的绯红之心。最终 **419,284 / 400,000**，还剩一手，已经进入底注 9。游戏原生保存的 `deck_usage.b_plasma.wins[4]` 从 0 增加到 1，其他注胜场不变。中途一次在自然盲注选择存盘点冷启动以接入正常的小丑拖动；重启前后核对 14 个可见字段一致，未恢复或更换档案。另一次 IPC 确认文件短暂锁定只读取当前状态，没有重放动作。

**成就：** 原档收藏 339/340，只缺石头小丑。通过牌局正常取得石头牌，并在第 5 局拿到石头小丑。副本 340/340，Steam 官方客户端正常连接；以只读 getAchievement 对比 31 个 ID，新增 **Completionist（BAL_29）**，**28 → 29/31**。[核验收据](runs/ladder-copy60/achievement.json) · [Steam 前](runs/ladder-copy60/platform-before.json) · [Steam 后](runs/ladder-copy60/platform-after-black.json)。没有直接发放成就或写成就标志。剩余两项是 Completionist+（全部牌组金注）与 Completionist++（全部小丑金贴纸），本次未解锁。

**文件隔离：** 正常游戏加载的 `%APPDATA%\Balatro` 未写入。最后复核 settings、1/profile、1/meta、1/save 与开始时的 SHA-256 全部一致；原档仍是黑注胜场 0、底注 1。Steam 成就是账号级，已解锁；收藏进度和通关胜场属于副本文件。不需要导回原档即可打开副本：

- 副本：`%APPDATA%\PiBalatroLadder-73652c329b7e\`。复制时选用当前 1 号档及设置，不读写其它槽位。
- **[Open-Balatro-Copy.cmd](Open-Balatro-Copy.cmd)**：关闭 Balatro 后运行。在独立 identity 中打开自己的游戏，纯手动无代打，无需替换原档。启动器通过归档校验，除 identity、窗口标题和目录断言外使用原版游戏文件。不会在启动时复制备份覆盖当前副本。
- 通关时的只读用途快照：`.runtime/copy60/exports/black-cleared/`；冻结权重及明确父收据：`.runtime/copy60/ladder/stake-4/frozen/`。个人存档未打包进公开模型。

## 模拟器与真机的差异

黑注的小样本评估使用完整解锁和冻结的 L6 神经权重（`b7fb4eb185f4d7c3a18796b426964132aab573c935a0f1fcc751444fbbd587e4` 对应完整候选），公开状态重采样搜索。与旧版黑注 26/40 **不是同一场面板，不合并样本数**。规则改为 60% 时沿用最新已预注册的结果，没有重抽。副本实机保留原有解锁：同一组神经参数读取原生可见数据，用普通操作执行；出牌预览是近似，另有正常拖牌、成就选牌等规则。七次实打不是 65% 真机胜率的验证；实机的冻结记录同时保存通关时桥代码的哈希。

## 蓝注训练

从黑注冻结权重的字节相同副本开始，18 轮、每轮 192 个新开局，**3,456 个训练局**，选择了事先列出的 6、12、18 轮检查点中的最佳者，分别为 34、33、35 / 64。首次正式验收 18/40，未启动原生蓝注。此后没有用这个候选更换种子重考：

- 针对跳盲和刷新，用 **512 个训练决策 × 2 个行动 × 3 个共同独立的可能未来 = 3,072 条完整后续对局**。跳盲 / 刷新直接覆盖原行动降到 [25/64](runs/ladder-copy60/blue-causal-1b-dev/summary.json)，未采用。
- 末手弃牌扩大候选并另用独立世界复判，开发集 [35/64](runs/ladder-copy60/blue-odds1-dev/summary.json)，没有净胜局改善。
- 新增 **2,304 个完整蓝注采样对局**，收集 117,469 个可见决策状态，按整个牌局分训练与验证，拟合蓝注局面价值。第一个开发面板提高 1 胜至 [36/64](runs/ladder-copy60/blue-vdev1/summary.json)，第二个开发面板从 35/80 降到 [33/80](runs/ladder-copy60/blue-valid2-value/summary.json)，没有因此发起新的正式抽检。

## 全成就续训

蓝注在第 18 轮神经权重上继续训练买牌、换牌和现金管理。每轮用 32 个新种子对比 13 个策略，10 轮共 4,160 局、320 个不同训练种子。第 10 轮在第一组 64 个开发种子上由 35 胜提高到 38 胜，另一组 80 个种子上由 35 胜提高到 42 胜。[开发与确认](runs/ladder-copy60/blue-dec03-selection/decision.json)

从独立的 2,304 局记录了 46,478 个选盲状态，用来估计小丑价值。直接按估值换牌的两个版本在开发集分别为 24/64 和 18/64。最终选用第 10 轮买牌策略，固定参数后另抽 40 个种子正式验收，得到 **22/40**，逐局完成终局重放。[各候选对比](runs/ladder-copy60/blue-dec03-selection/development.json) · [第二次正式验收](runs/ladder-copy60/blue-portfolio-gate-2/summary.json)

其余牌组从副本真实胜场的下一注起步，同样先通过模拟验收，再正常开局。[各牌组原生胜场、金贴纸与 Steam 进度](ACHIEVEMENTS.md)

第三次蓝注验收使用第 10 轮参数，并在资金足够、分数构筑偏弱的商店比较离店、刷新、买牌及换牌。模拟时每个选择在独立重采样的相同局面中打到下一次 Boss 结算，再用另一批可能的牌序确认。两组开发分别为 **39/64** 和 **43/80**，每组各挽回 1 场、各有 4 局的行动序列改变。[配对比较](runs/ladder-copy60/blue-dec03-selection/rescue-decision.json)

候选锁定后，第三张正式考卷得到 **24/40**。其中搜索检查 107 次，在这 40 局沿用了基础策略的选择。三张考卷的种子不同，胜场差额不能单独归因于搜索。正式面板的 40 条行动序列在原模拟器上逐局重放，终局、胜负、分数和底注均一致。[正式证据](runs/ladder-copy60/blue-boss-shop-gate-3/gate.json) · [独立重放核验](runs/ladder-copy60/blue-boss-shop-gate-3/upstream-replay.json)

原生蓝注三局均从游戏的正常开局入口开始。前两局止于底注 2 和 6，第 3 局以 **553,352 / 400,000** 战胜翠绿之叶，进入底注 9。副本等离子蓝注胜场由 0 增至 1，原档四个文件仍与起始哈希一致。原生控制器使用相同的神经参数，按牌桌与“查看牌组”界面的可见信息估分，并通过游戏正常操作。原生商店的搜索对明确可买和可换的小丑比较抽样手牌，模拟器的搜索还包含刷新及更长的续局。[原生终局](runs/ladder-copy60/stake-5-native/terminal.json) · [胜场与冻结核验](runs/ladder-copy60/stake-5-native/receipt.json) · [Steam 读数](runs/ladder-copy60/stake-5-native/platform-after.json)

## 紫注训练

原生蓝注首胜后，从已冻结的完整策略派生紫注。第一轮训练使用 4,608 个新开局。与继承参数相比，第 12 轮在同一批 64 个种子上从 13 胜提高到 19 胜，其中挽回 7 局、失去 1 局。在另一批 80 个种子上从 25 胜变为 24 胜，其中挽回 2 局、失去 3 局。第 24 轮及两个商店训练版本在首批开发集分别赢了 15、12、13 局。[训练计划](runs/ladder-copy60/stake-6-backbone-first/plan.json) · [开发对照](runs/ladder-copy60/stake-6-selection/development.json) · [独立确认](runs/ladder-copy60/stake-6-selection/decision.json)

随后从第 12 轮参数继续，增加从自然到达的底注 4–8 局面开始的训练。每个局面重新采样两组未知牌序，各用两条策略轨迹打到终局。另一项实验让策略在同样能过盲的出牌中比较现金、消耗牌和永久成长；它在 64 局中改变了 75 次出牌，最终赢了 16 局，父策略赢了 19 局。[后半程训练](runs/ladder-copy60/stake-6-late-paired/plan.json) · [过盲出牌比较](runs/ladder-copy60/stake-6-economic-finish-1/A-metrics.json)

这组后半程训练完成了 4,096 个完整新开局和 6,144 次续局。第 16 和第 32 轮在 64 个开发种子上分别赢了 16 和 15 局。另一组训练用 3,072 个新开局、53,257 个选盲局面估计不同小丑的作用，并据此继续训练买牌和换牌策略。[后半程训练结果](runs/ladder-copy60/stake-6-late-paired/development.json) · [小丑估值验证](runs/ladder-copy60/stake-6-build-values/summary.json)

小丑协同策略的两个版本在开发集分别赢了 18/64 和 17/64，参照版本为 19/64。在新的完整训练对局上比较了 12 种紫注参数组合，选出的策略改变了开发集 45 局的行动，但胜场仍为 19/64。固定的 24/40 正式考卷尚未启用。[协同策略比较](runs/ladder-copy60/stake-6-interactions-selection/decision.json) · [组合策略比较](runs/ladder-copy60/stake-6-adapter-mixture/decision.json)

随后在 299 个面临出局的局面上比较出牌和弃牌，从可见的手牌、已弃牌和剩余牌组成重建独立牌局，再由训练策略打到本盲注结算。两轮抽样共评估 11,192 个可能结果，改选 7 次，开发集仍为 19/64。[逐局对照](runs/ladder-copy60/stake-6-neural-round/decision.json) · [抽样与改选记录](runs/ladder-copy60/stake-6-neural-round/search-A.json)

对已选的一手牌调整小丑顺序，在第一批 64 局由 19 胜升至 20 胜，在独立 80 局仍为 24 胜。进一步的训练把 11 个其他牌组的 12,672 个训练开局中学到的参数变化，按不同权重加到紫注策略上，保留已通关蓝注的继承关系。[排序实验](runs/ladder-copy60/stake-6-joker-order/decision.json) · [跨牌组训练计划](runs/ladder-copy60/stake-6-cross-deck/plan.json)
