# 五类预定短信案例

在第一种子 20261120、800 条训练短信的三个主模型中，真实垃圾短信第 166 行有 24/27 次词元命中共同词表。NB 判为 spam，LR 和线性 SVM 均判为 ham。真实正常短信第 8 行则被三者共同误拦。两条短信分别展示了同一表示上的方法分歧，以及三种方法都失手的情形。[五例逐项证据](case-evidence.csv)

## 预定顺序、资格与最小代表行

实验 `sms-formal-001/1.0`，设计 v1.2.2，数据版 `research-1`。固定评价集 R 含 1,006 个精确文本组代表，其中 876 条 ham、130 条 spam。按锁定角色取三个主模型，在同一 `sample_id` 上比对真值与默认预测。按表内顺序，每类先排除已选样本，再排除与此前入选样本同家族的其他样本。从剩余集合对代表原始行号取数值最小值。下表的分母是相关真实类别的代表数，分歧行的分母为整个 R。[锁定角色与规则](../../experiments/sms-formal-001/selection-lock.json) · [评价身份和真值](../../experiments/sms-formal-001/evaluation-inputs.csv) · [保存的类别及资格](../../experiments/sms-formal-001/case-selection.csv)

| 顺序与类别键 | 资格条件 | 合格／分母 | 剔除已选身份 | 另剔除同家族 | 剩余 | 最小代表行 |
|---|---|---:|---:|---:|---:|---:|
| 1　`common_fn` | 真实 spam，三法均判 ham | 16/130 | 0 | 0 | 16 | 55 |
| 2　`any_fp` | 真实 ham，至少一法判 spam | 6/876 | 0 | 0 | 6 | 8 |
| 3　`any_disagreement` | 三法的默认标签有分歧 | 24/1,006 | 0 | 0 | 24 | 166 |
| 4　`all_correct_spam` | 真实 spam，三法均检出 | 94/130 | 0 | 0 | 94 | 9 |
| 5　`all_correct_ham` | 真实 ham，三法均放行 | 870/876 | 0 | 0 | 870 | 21 |

24 条分歧含 4 条真实 ham 和 20 条真实 spam。4 条 ham 同时符合“任一误拦”，另有 2 条 ham 被三者共同误拦。资格集合因此有交叠。五个入选身份和五个家族各异，五类均有可选代表。若原始资格数为零，原因记为 `no_eligible_sample`。若全部合格身份因前项选例或家族约束而用尽，原因记为 `previously_selected_sample_or_family`，对应位置留空。[资格明细](case-evidence.csv) · [按模型和代表保存的 R 预测](../../experiments/sms-formal-001/final-predictions.csv)

## 三种默认预测与分数

三者共用表示 `s20261120-n800-F002-7b7fcc41c2b6ba02`。NB 的 α=0.01，模型／运行号为 `s20261120-n800-NB-p0p01`。LR 的 C=10，模型／运行号为 `s20261120-n800-LR-p10`。线性 SVM 的 C=1，模型／运行号为 `s20261120-n800-SVM-p1`。[表示索引](../../experiments/sms-formal-001/features/index.csv) · [候选与运行号](../../experiments/sms-formal-001/candidates.csv)

| 代表行 | 真值 | NB 标签与分数 | LR 标签与分数 | SVM 标签与分数 | 命中词元／全部词元 | 非零词项数 |
|---:|---|---|---|---|---:|---:|
| 55 | spam | ham −2.3867 | ham −1.7466 | ham −0.4796 | 14/22 | 12 |
| 8 | ham | spam +0.0658 | spam +0.0896 | spam +0.0755 | 14/25 | 11 |
| 166 | spam | spam +1.9564 | ham −0.6647 | ham −0.0857 | 24/27 | 20 |
| 9 | spam | spam +12.7378 | spam +2.9578 | spam +1.1302 | 21/25 | 19 |
| 21 | ham | ham −5.8385 | ham −4.2389 | ham −1.0860 | 6/8 | 6 |

NB 的 `log_P_spam_minus_log_P_ham` 为两类对数后验之差。LR 和 SVM 的 `decision_function_oriented_to_spam` 是各自朝向 spam 的判别分数。三种默认边界均为 0，正分在 spam 一侧，负分在 ham 一侧。这三个模型各有 1,006 个有限分数，精确零分均为 0 条，各自分数的符号和保存的默认标签逐条一致。表中分数保留四位小数。跨模型的分值大小没有共同刻度。覆盖按该表示在未改写输入上的词元出现次数统计，重复词可多次命中，非零词项数按矩阵中的不同特征计数。[全精度分数、分数名和覆盖键](case-evidence.csv) · [逐样本覆盖](../../experiments/sms-formal-001/features/coverage-samples.csv)

## 五则保存的脱敏文本及解释

以下仅列 `cases.csv` 对应入选行的 `redacted_text`，保留原有遮盖、标点和大小写。展示中的占位符只属于脱敏副本。分数和覆盖均取自上表对应的保存记录。[案例原表](../../experiments/sms-formal-001/cases.csv)

**第 55 行，共同漏检。** 三法放行了这条 spam。展示副本保留了回复、结束提示和大量遮盖项。未命中的 8 次词元与这次漏检同时出现。保留下来的特征在各方法中的权重、NB 的类别先验或线性模型的截距也可能影响标签。现有案例没有逐词贡献记录。

> [detail]. [detail]: [detail] and the [detail] play [detail]. [detail] or [detail]? End? Reply END [detail]

**第 8 行，共同误拦。** 该 ham 属于有任一误拦的 6 条之一，也属于三法均误拦的 2 条之一。请求确认及按键提示的措辞与推广短信可能相似。三法的分数各自在零以上，11 个非零词项和模型各自的判定规则也可能共同起作用。从遮盖后的文字无法确定触发误拦的具体词。

> As per your request '[detail] ([detail])' has been set as your [detail] for all [detail]. Press *[number] to [detail] your friends [detail]

**第 166 行，仅 NB 正确检出。** 同一条 spam 同时出现订单和下载提示。三种方法共享这 24 次命中及 20 个非零词项，分数却分处各自边界两侧。不同的估计方法、损失函数和已选参数可能使相同输入得到不同标签。同条件全部 R 上，NB 的 FP/FN 为 5/20，LR 为 3/32，SVM 为 3/27，对应真实分母为 876/130。这一行说明 NB 在该条件下少漏的一个具体身份，较多误拦的代价须同时看整个 R。[同条件三法的原计数](../../experiments/sms-formal-001/main-by-seed.csv)

> [detail] Ur order is on the way. U SHOULD receive a [detail] [number] download UR content. If U do [detail], [detail]. [detail]. tv on UR mobile [detail]/service [detail]

**第 9 行，共同正确检出。** 展示副本保留获奖、兑奖和时限等信息，三法均检出这条 spam。它与第 55 行同为真实 spam，两个样本的默认结果相反。共同检出与这些可见措辞相容，尚无单独检验某个词、词组或大小写影响的证据。

> WINNER!! As a [detail] network customer you have been selected to [detail] £[number] prize reward! To claim call [number]. Claim code [detail]. Valid [number] hours only.

**第 21 行，共同正确放行。** 这是一条询问姓名的简短 ham，8 次词元中有 6 次命中，三种方法均放行。与第 8 行对照可见，同为 ham 既有一致正确，也有一致误拦。短句长度、所含词项及模型权重的作用在这两例中无法分别估计。

> Is that [detail] how you [detail] his name?

## 复核与引用范围

由 `category` 和 `case_order` 定位资格，用 `sample_id` 连接真值、精确组和家族，用 `model_id,sample_id` 定位保存的默认预测与分数，用 `feature_id,R,sample_id` 定位覆盖。图表可用代表行作短标签，机读数据保留完整身份、全精度分数、各方法运行号及原样脱敏文本。[五例逐项证据](case-evidence.csv)

固定规则覆盖成功、失败和分歧。各类合格数适用于该种子、规模和这 1,006 个代表。每类展示一个最小代表行，五个展示案例不能用来估计某种措辞的普遍率或评估其他语料。遮盖降低了人工说明原语义的能力，模型分数也没有提供逐词归因。[实验版本与条件](../../experiments/sms-formal-001/README.md) · [覆盖核验与局限](coverage-verification.md)
