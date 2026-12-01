# How Training Size and Retuning Change SMS Filtering Errors

This is the source distribution for the CS5487 project by Xing Chunjie and Zhang Qi.
The [accepted report](<report/CS5487_PROJECT_REPORT_邢淳杰(72655910)_张琦(72655380).pdf>) and the
[frozen experimental results](experiments/sms-formal-001/README.md) accompany the code.
[Project repository](https://github.com/AnthonyCJ/cs5487-mlpp-project)

Open PowerShell in the directory containing this README. All paths below are relative to that directory.
Use 64-bit Python 3.12.4 for the full reproduction. If installing it on Windows, choose the
64-bit installer and make that interpreter available as `python` in the shell.
[Python 3.12.4 release and installers](https://www.python.org/downloads/release/python-3124/)

## 1. Quickly verify the supplied results

```powershell
python -B analysis/sms-formal-001/verify-results.py
```

This command uses the Python standard library. It reads the saved predictions and roles,
recomputes the metrics and paired outcomes, and checks the supplied analysis files in place.
A successful run ends with `13 table reconciliations; 0 differences` and exit code 0.
It performs zero fits. The checked tables are under `analysis/sms-formal-001/` and
`experiments/sms-formal-001/`.

## 2. Retrain from the original SMS data

```powershell
python -m venv ../.venv-sms
../.venv-sms/Scripts/python.exe -m pip --disable-pip-version-check install -r requirements.txt
../.venv-sms/Scripts/python.exe -B reproduce.py --output ../sms-reproduction
../.venv-sms/Scripts/python.exe -B reproduction/compare.py --output ../sms-reproduction
```

Use a new or empty output directory. The environment and results above are siblings of the source
directory. To keep a previous run, choose a different empty location in both commands that take
`--output`. Dependency installation requires access to a Python package index or a cache of its wheels.
The complete dataset is included.

The input text is [SMSSpamCollection](data/raw/uci-sms-spam-collection/SMSSpamCollection).
The runner copies only the raw file, the research design, the frozen protocol and membership ledger,
and the required Python sources to the new working tree. It regenerates every representation,
classifier, selection and prediction. The separate comparison command reads the supplied results
after the run has completed.

1. Check the SHA-256 and physical LF offsets of all 5,574 raw lines as bytes. The ledger supplies
   original row identities, exact-text group representatives, template families, previous exposure
   flags and the frozen roles. Those historical assignments are required to reconstruct the split.
   Exact grouping uses lowercase and collapsed whitespace. The family rule also masks URLs and
   digit runs. Check T/E/R group and family disjointness and exclude Q/W. Before the lock, decode
   only the allowed training and development representatives by byte range. Individual R labels
   and messages stay sealed.
2. For each seed (20261120, 20261121, 20261122), rank T representatives within each label using
   the protocol hash. Take nested prefixes of 140/20, 700/100 and 1,750/250 ham/spam messages.
   Train on original representative texts in source-line order. Fit one word TF–IDF per draw and
   size. Fit MultinomialNB, logistic regression and LinearSVC on its shared matrix, three candidates
   each. Among eligible candidates select the first within 1e-12 of the best unrounded macro-F1
   on the same 600 E messages. For each small-set reference, take the parameter selected at 2,000
   in that draw and use the candidate fitted at the small size.
3. Write, reread and validate the new selection lock, including model and representation hashes,
   27 main and 18 reference roles, R identities, baseline, analysis and case rules. Open the 1,006
   locked R representatives once for joint evaluation. Write and reread **all** per-message predictions,
   coverage rows, pooled coverage and all-ham baseline results before computing R metrics or selecting
   cases. Only the five rule-selected messages are reread for redacted case text. All roles share the
   same 876 ham and 130 spam representatives.

The runner prints `COMPLETE` after all six stages and writes `../sms-reproduction/run-summary.json`.
Stage times, input hashes and fit counts are recorded there. The separate comparison command
writes `../sms-reproduction/comparison.json`. For each new result below, open
`../sms-reproduction/experiments/sms-formal-001/`. The supplied reference uses the same filenames
under `experiments/sms-formal-001/` in this directory.

## Tested environment, time and outcome

The commands above were run from a clean copy on 64-bit Windows 11 build 26300, PowerShell 7.6.9,
Anaconda's 64-bit Python 3.12.4 and pip 24.0. The isolated environment used NumPy 1.26.4, SciPy 1.13.1,
scikit-learn 1.4.2, joblib 1.4.2, threadpoolctl 2.2.0 and pandas 2.2.2. The runner sets native
thread limits before starting the numerical libraries and runs one training job at a time.

| Command | Measured wall time | Observed result |
| --- | ---: | --- |
| Quick verification | 0.97 s | 13 table checks, zero differences |
| Create the virtual environment | 7.61 s | Isolated Python environment |
| Install dependencies | 64.17 s | All six pinned packages installed |
| Retrain and evaluate | 31.37 s | 9 TF–IDF fits, 81 classifier fits, 36 distinct classifiers and one baseline on R, 37,222 prediction rows |
| Compare the new run | 2.20 s | All labels, counts, selections and report metrics matched. The strict continuous-score check returned exit code 2. |

The comparison checks sample keys and labels exactly. It compares unrounded numeric results
with an absolute tolerance of 2e-12 and a relative tolerance of 1e-12, then separately checks
Table 1 at its printed precision. In `comparison.json`, each difference carries its table,
row key, field, reference value and reproduced value.

| Comparison exit | Meaning |
| --- | --- |
| 0, `MATCH` | Every requested field matches under its comparison rule. |
| 2, `SCORE_DIFFERENCES_ONLY` | Report results, labels, counts and selections match. At least one finite decision score differs beyond tolerance. |
| 1 | A result or input check failed. Inspect the printed error or the differing fields in `comparison.json`. |

On the tested installation, the 2000-message LR model for seed 20261121 had 2,600 training/E
scores and 1,006 R scores outside tolerance. Another 61 entries repeat those scores in derived
tables. The largest absolute difference was 1.96e-11. For example, the score for R representative
L00008 was −0.052054464860358696 in the supplied run and −0.0520544648412371 after retraining.
Both classify this message as ham. All 128,520 training/E labels and all 37,222 R labels matched.
The settings, error identities, coverage, confusion counts and reported metrics agreed.

## Check the report against the output

| Report location | File and check |
| --- | --- |
| Fig. 1, p. 3, study design | `isolation.json`, `subsets.csv`, `selection-scores.csv`, `selection-lock.json` and its readback give the split, nine subsets, E choices and locked roles. `evaluation-log.json` and `r-access.csv` record the subsequent joint evaluation and case reads. |
| Table 1, p. 5 | In `main-2000.csv`, read each method's `macro_f1`, `fpr` and `fnr` columns ending in `_mean`, `_min` and `_max`. Multiply rates by 100 for the displayed percentages. The three fitted methods have three draw values. The all-ham baseline is evaluated once (`n_values=1`). |
| §4.1, p. 5, paragraph following Table 1 | Filter `main-by-seed.csv` to `size=2000` and methods LR/SVM. In seed order both have `fp` of 2, 1, 0. LR has `fn` of 14, 21, 15 and SVM has 12, 16, 11. For **each seed**, join both `model_id` values to `final-predictions.csv`, filter `y_true=ham`, `y_pred=spam`, and compare the sets of `sample_id`. They agree within each draw. |
| Fig. 2, p. 6 | Use the three draw values of `fpr_pct` and `fnr_pct` in `scale-curves.csv` for each size/method. Mark their mean and observed range. The baseline gives 0% FPR and 100% FNR. Token hits, total occurrences and zero vectors are in `features/coverage-summary.csv`. |
| Table 2, p. 7, and Table 4, p. 11 | `paired-errors-summary.csv` contains three-draw summaries of `delta_fp`, `delta_fn` and `delta_macro_f1`. `paired-errors.csv` lists all 18 within-draw pairs, settings and counts (`reference_` → `main_`). Differences are retuned minus reused. `paired-error-changes.csv` identifies individual changes. |
| Table 3, p. 8 | For seed 20261120 and size 800, `cases.csv` gives each category, representative, true label, three default predictions, `coverage_hit_tokens` and `coverage_total_tokens`. Match raw identities to `features/coverage-samples.csv` by representation and sample. |

The [formal design](docs/research/formal-experiment-design.md) and
[protocol](experiments/sms-formal-001/protocol.json) specify the data isolation, fixed candidates,
tie order, default decisions, coverage and evaluation rules.

## Authors, data and citations

Xing Chunjie selected the topic, designed the study, ran the training-size experiment and created
the slides. Zhang Qi ran the small-set retuning versus reuse experiment and improved the slides.
Both authors reviewed the literature, checked the splits and protocol, combined results and
discussed the error trade-offs and limitations. See *Author Contributions* on report p. 9.

Almeida, T. and Hidalgo, J. (2011), *SMS Spam Collection* v.1, UCI Machine Learning Repository,
[DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original files are retained with their [source record](data/raw/uci-sms-spam-collection/source.json)
and [original notice, citation and disclaimer](data/raw/uci-sms-spam-collection/readme).
Derivations include grouping, sampling, feature extraction, classification and case redaction.
The collection paper is Almeida, Gómez Hidalgo and Yamakami (2011), *Contributions to the Study of
SMS Spam Filtering*, [DOI 10.1145/2034691.2034742](https://doi.org/10.1145/2034691.2034742).
Software and method references are listed on report p. 10.
