# SMS classification figures

Experiment `sms-formal-001/1.0`, data edition `research-1`, experimental design v1.2.2. The training draws use seeds 20261120, 20261121 and 20261122 and share the same 1,006 equally weighted held-out representatives. Ham denotes legitimate messages and spam denotes unwanted messages. Observed ranges describe variation across these training draws.

## F01 · Selection and held-out evaluation

**Report caption**

T supplies the training messages, E is the development set, and R is the sealed test set shared by all model roles.

**Method paragraph**

Exact-text representatives were split by message family. Each seed drew nested sets of 160, 800 and 2,000 messages from T. Vocabulary and IDF were fitted separately on each of the nine seed-by-size subsets. The resulting training matrix supplied all candidate classifiers for that subset. Each fitted representation transformed the same E, where macro-F1 selected a parameter for each method and size. The small-set reference borrowed only the parameter value chosen on E at 2,000 for the same seed and method. It used the candidate already fitted at that value on the same small training set. The 81 candidate fits supplied 27 main roles and 18 reference roles, representing 36 distinct classifiers. The roles, evaluation IDs, case rules and all-ham baseline were locked before the single joint evaluation on R. False alarms, misses and cases use the saved default predictions.

[Representations and training matrices](../../../../../experiments/sms-formal-001/features/index.csv) · [Development selection](../../../../../analysis/sms-formal-001/protocol-selection.csv) · [Model roles and parameter sources](../../../../../analysis/sms-formal-001/protocol-roles.csv) · [Locked roles and evaluation IDs](../../../../../experiments/sms-formal-001/selection-lock.json) · [Evaluation chronology](../../../../../experiments/sms-formal-001/evaluation-log.json)

## T01 · Main comparison at 2,000 training messages

**Report caption**

The false-positive rate (FPR) counts ham messages blocked out of 876. The false-negative rate (FNR) counts spam messages missed out of 130.

**Adjacent results**

Linear SVM and logistic regression both averaged 0.114% false positives. Their mean miss rates were 10.00% and 12.82%, respectively. In the second draw (20261121), NB missed fewer spam messages than SVM (14/130 versus 16/130) and blocked more ham (3/876 versus 1/876).

**Presentation**

At 2,000 training messages, SVM missed 2, 5 and 4 fewer spam messages than LR on the three draws. Their false-alarm counts matched on each draw (2, 1 and 0 out of 876). In the third draw, LR still missed 15/130 spam messages and SVM missed 11/130.

[Full recall and first-seed confusion counts](../../../../../analysis/sms-formal-001/main-2000.csv) · [Per-seed counts and denominators](../../../../../analysis/sms-formal-001/by-seed.csv)

## F02 · Training size and the two error rates

**Report caption**

Points are means over three training draws on the same R. End caps show the observed minimum and maximum. The two panels use different vertical scales.

**Adjacent results**

At 160 training messages, NB had the lowest mean miss rate (27.18%) and the highest mean false-alarm rate (0.989%). The draws share a test set and can share training messages.

[Counts, rates and plotting keys](../../../../../analysis/sms-formal-001/scale-points.csv) · [Per-seed comparisons](../../../../../analysis/sms-formal-001/by-seed.csv)

## T02 · Parameter adaptation on the same small set

**Report caption**

False positives count ham messages blocked out of 876. False negatives count spam messages missed out of 130.

**Adjacent results**

On the same 160 training messages (seed 20261120), switching from the reference to the size-specific linear SVM cut misses by 21 (74/130 to 53/130) and added 2 false alarms (0/876 to 2/876).

On the same 800 training messages (seed 20261121), switching from the reference to the size-specific NB cut false alarms by 4 (5/876 to 1/876) and added 3 misses (21/130 to 24/130).

**Paired-count detail**

The three-role order is the 2,000-message main model, the small-set reference, then the main model on that same small set. Only the last two roles enter the paired differences. In that order, SVM has FP 2 → 0 → 2 and FN 12 → 74 → 53. NB has FP 3 → 5 → 1 and FN 14 → 21 → 24. Each FP count uses 876 ham and each FN count uses 130 spam. Nine of the 18 pairs use the same fitted run on both sides.

[Six-row summary](../../../../../analysis/sms-formal-001/adaptation-summary.csv) · [All 18 pairs, original three-role counts and run identities](../../../../../analysis/sms-formal-001/adaptation.csv) · [Individual corrected and introduced errors](../../../../../experiments/sms-formal-001/paired-error-changes.csv)

## T03 · Five prespecified cases

**Report caption**

Five prespecified SMS cases · 800 条训练，首种子 20261120

**Adjacent results**

L00055 ends with “End? Reply END [detail]”. It is spam, yet NB, LR and linear SVM all labelled it ham. L00009 includes “£[number] prize reward! To claim call [number].” It is also spam, and all three models detected it. The excerpts preserve the original redactions.

**Presentation**

只有 NB 检出 L00166（800 条训练，首种子 20261120）。脱敏摘句为 “Ur order is on the way.”。真值为 spam，NB 判 spam，LR 和线性 SVM 判 ham。该短信有 24/27 次词元命中词表。

**Spoken follow-up**

在 2,000 条训练条件下，三个种子中的 NB、LR、线性 SVM 都检出了同一条 L00166，共 9/9 个主模型。

**Case-selection detail**

The five cases retain their locked categories and first eligible representative identities. For the disagreement category, 24 of the 1,006 held-out messages met the selection rule. For the individual message L00166, 24 of 27 token occurrences hit its fitted vocabulary. Model-specific scores and their directions are available in the case-selection notes.

[Case identities, original redactions and token counts](../../../../../analysis/sms-formal-001/case-evidence.csv) · [Case eligibility and score definitions](../../../../../analysis/sms-formal-001/cases.md) · [Saved predictions by model and sample](../../../../../experiments/sms-formal-001/final-predictions.csv)

