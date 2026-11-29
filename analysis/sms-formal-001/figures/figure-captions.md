# Captions for the SMS classification figures

All five figures use experiment `sms-formal-001/1.0`, data edition `research-1`. Each training draw uses the same development set E for selection. Final evaluation set R contains 1,006 equally weighted exact-text representatives, including 876 ham and 130 spam.

## F01 · Training, selection and held-out evaluation

Three seeded draws form nested training sets of 160, 800 and 2,000 messages. Only the corresponding training set fits the vocabulary, IDF and candidate classifiers. E selects the parameter within each draw, size and method. A small-set reference takes the parameter selected at 2,000 for that seed and method and uses a candidate already fitted on the same small set. The roles and evaluation IDs are locked before all models share one evaluation on R. [Roles](../protocol-roles.csv)

## T01 · Main comparison at 2,000 training messages

Across three training draws, linear SVM and logistic regression both average 0.114% false positives. Their mean false negative rates are 10.00% and 12.82%, respectively. SVM misses 2, 5 and 4 fewer spam messages at the same false-positive counts. At seed 20261121, NB has 3/876 false positives and 14/130 false negatives (macro-F1 0.9610), compared with 1/876 and 16/130 for SVM (0.9605). The all-ham baseline has 0/876 false positives and 130/130 false negatives. Brackets show the observed minimum and maximum across training draws. [Main comparison](../main-2000.csv) · [Counts by seed](../by-seed.csv)

## F02 · Training size and the two error rates

All three draws use the same 876 ham and 130 spam for evaluation. Points give the mean across draws. End caps show the smallest and largest observed rates. With 160 training messages, NB has the lowest mean false negative rate (27.18%) and the highest mean false positive rate (0.989%). At 2,000 messages, SVM averages 10.00% false negatives. The single all-ham baseline blocks 0/876 ham and misses 130/130 spam. The two panels have different vertical scales. Training draws overlap and reuse R, so the ranges describe variation across these draws. [Plot values](../scale-points.csv)

## T02 · Parameter adaptation on the same small training set

Each of six size-by-method cells summarizes three paired differences, measured as the small-set main model minus its same-set reference. For SVM at seed 20261120, false negatives are 12, 74 and 53 (each out of 130) for the 2,000-message main model, 160-message reference and 160-message main model. False positives are 2, 0 and 2 (each out of 876). Choosing the local parameter corrects 21 misses and introduces two false alarms. For NB at seed 20261121, the 2,000-message main model, 800-message reference and 800-message main model have 3, 5 and 1 false positives and 14, 21 and 24 false negatives. The local choice corrects four false alarms and introduces three misses. Nine of the 18 pairs use the same fitted run on both sides. [Six-cell summary](../adaptation-summary.csv) · [All 18 pairs and changed cases](../adaptation.csv)

## T03 · Success, failure and disagreement in five prespecified cases

800 条训练，首种子 20261120。Five cases were selected in the prespecified category order, excluding samples and families already selected. Only NB detects the spam message L00166 (“Ur order is on the way.”), with 24 of 27 token occurrences in the fitted vocabulary. LR and SVM miss it. All three methods miss L00055 and detect L00009. These examples describe particular decisions. At 2,000 training messages, all nine main models detect the same L00166. [Case identities, labels and coverage](../case-evidence.csv)
