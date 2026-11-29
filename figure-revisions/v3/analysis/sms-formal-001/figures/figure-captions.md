# SMS classification figures

The three training draws use seeds 20261120, 20261121 and 20261122. Each uses the same 1,006 held-out message representatives, with equal weight per representative. Of these, 876 are legitimate (ham) and 130 are spam. Ranges describe variation across training draws. Experiment `sms-formal-001/1.0`, data edition `research-1`, experimental design v1.2.2.

## F01 · Model selection and held-out evaluation

**Report caption**

T is the training pool, E the development set, and R the held-out test set.

**Method paragraph**

We split message representatives by family. For each seed, we drew nested sets of 160, 800 and 2,000 training messages from T. We fitted the vocabulary and inverse document frequencies on each training subset and used the resulting features to fit its candidate models. On E, macro-F1 selected one setting for each method at each size. For a small-set reference, we took the setting selected on E at 2,000 messages for the same seed and method, then used the matching candidate already fitted on that small subset. The nine representations and 81 candidate fits supplied 27 main roles and 18 reference roles, covering 36 distinct classifiers. Before opening R, we locked the model roles, evaluation identities, case rules and always-ham baseline. One joint evaluation on R supplied all saved default predictions.

**Spoken text**

Each training subset supplied its own features and models. The development set selected the settings. We locked the models and evaluation plan before testing them together on R. For a small-set reference, we borrowed only the setting and used a model already fitted on that small set.

[Representations and training matrices](../../../../../experiments/sms-formal-001/features/index.csv) · [Development selection](../../../../../analysis/sms-formal-001/protocol-selection.csv) · [Model roles and parameter sources](../../../../../analysis/sms-formal-001/protocol-roles.csv) · [Locked roles and evaluation identities](../../../../../experiments/sms-formal-001/selection-lock.json) · [Evaluation chronology](../../../../../experiments/sms-formal-001/evaluation-log.json)

## T01 · Comparison at 2,000 training messages

**Report caption**

FPR is the percentage of 876 legitimate messages blocked. FNR is the percentage of 130 spam messages missed.

**Adjacent results**

On draw 2, NB missed fewer spam messages than SVM (14 vs 16) but blocked more legitimate messages (3 vs 1).

**Slide title**

At 2,000 training messages, SVM had fewer misses than LR with equal false-alarm counts in every draw.

**Spoken text**

Each column is one training draw. Compared with logistic regression, linear SVM missed two, five and four fewer spam messages. They blocked the same number of legitimate messages in each draw. In the third draw both blocked zero of 876, while LR missed 15 of 130 spam messages and SVM missed 11.

[Full recall and first-seed confusion counts](../../../../../analysis/sms-formal-001/main-2000.csv) · [Per-seed counts and denominators](../../../../../analysis/sms-formal-001/by-seed.csv)

## F02 · Training size and the two error rates

**Report caption**

Markers show means across three training draws on the same test set. Bars span the observed minimum and maximum. The panels use different scales.

**Adjacent results**

At 160 training messages, NB missed the least spam (27.18%) and blocked the most legitimate messages (0.989%) on average.

[Counts, rates and plotting keys](../../../../../analysis/sms-formal-001/scale-points.csv) · [Per-seed model identities](../../../../../analysis/sms-formal-001/by-seed.csv)

## T02 · Adaptation on the same small training set

**Report caption**

Negative ΔFP and ΔFN indicate fewer errors. Positive Δmacro-F1 indicates a higher score.

**Adjacent results**

At 160 messages (seed 20261120), SVM missed 21 fewer spam messages (74 to 53 of 130) and blocked two more legitimate messages (0 to 2 of 876).

At 800 messages (seed 20261121), NB blocked four fewer legitimate messages (5 to 1 of 876) and missed three more spam messages (21 to 24 of 130).

**Paired-count detail**

The first count is for the 2,000-message model. The next two are for the reference and the size-specific model on the same small set. The difference uses these last two counts. The SVM example has FP 2 → 0 → 2 and FN 12 → 74 → 53. The NB example has FP 3 → 5 → 1 and FN 14 → 21 → 24. The latter draw reverses both three-draw mean changes for NB at 800 messages (ΔFP +1.67 and ΔFN −3.67). Nine of the 18 pairs reuse the same fitted run.

[Six-row summary](../../../../../analysis/sms-formal-001/adaptation-summary.csv) · [All 18 pairs, original counts and run identities](../../../../../analysis/sms-formal-001/adaptation.csv) · [Individual corrected and introduced errors](../../../../../experiments/sms-formal-001/paired-error-changes.csv)

## T03 · Prespecified outcome categories and one disagreement case

**Report caption**

One case per prespecified outcome category (800 training messages, first seed 20261120).

**Adjacent results**

Before testing, we fixed the categories and the selection rule. After testing, we took the first eligible message by original line number in each category, excluding previously selected messages and families.

All three models missed L00055, a spam message ending “End? Reply END [detail]”. All three caught L00009, which included “£[number] prize reward! To claim call [number].”

**Slide title**

Only Naive Bayes flagged this spam message

800 training messages · First seed 20261120

**Spoken text**

The previous slide compared counts across three draws at 2,000 training messages. Here we follow one spam message at 800 training messages, using the first seed. Naive Bayes caught L00166. Logistic regression and linear SVM both missed it. The order and download excerpts come from the same message. The shared vocabulary covered 24 of 27 token occurrences in the full message.

**Spoken follow-up**

At 2,000 training messages, all three methods caught this same message in all three draws (9/9).

**Case-selection detail**

Of the 1,006 held-out representatives, 24 met the disagreement rule at 800 messages with the first seed. The linked evidence gives the eligibility counts, full redacted examples, vocabulary coverage and model-specific scores. The excerpts describe the message. Individual word contributions were not measured.

[Case identities, redacted texts and token counts](../../../../../analysis/sms-formal-001/case-evidence.csv) · [Case eligibility and score definitions](../../../../../analysis/sms-formal-001/cases.md) · [Saved predictions by model and sample](../../../../../experiments/sms-formal-001/final-predictions.csv)
