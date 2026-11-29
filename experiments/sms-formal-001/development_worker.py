"""Serial T/E jobs and the frozen scoring and coverage functions used by the archive."""

import inspect
import json
import os
import pickle
import sys
import tempfile
import threading
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from support import OUT, read_csv, read_json, sha_file, sha_json, utc, write_csv, write_json


PREDICTION_FIELDS = 'run_id split sample_id group_id y_true y_pred score score_name'.split()
COVERAGE_FIELDS = 'feature_id split sample_id hit_tokens total_tokens coverage reason nnz zero_vector'.split()
SUMMARY_FIELDS = ('feature_id split sample_count vocabulary_size matrix_rows matrix_cols nnz '
                  'zero_vectors hit_tokens total_tokens coverage reason').split()
FEATURE_FIELDS = ('feature_id seed size attempt_id vectorizer_path vectorizer_sha256 vocabulary_sha256 '
                  'idf_sha256 training_sha256 analyzer_sha256 versions_sha256 training_data_sha256 '
                  'feature_cache_key_sha256 metadata_path metadata_sha256 train_matrix_path train_matrix_sha256 '
                  'e_matrix_path e_matrix_sha256').split()
CANDIDATE_FIELDS = ('run_id model_id seed size method param attempt_id feature_id valid model_path '
                    'model_sha256 score_name priority metadata_path metadata_sha256 model_cache_key_sha256 '
                    'parameters_sha256 e_macro_f1 replay_status reason').split()
ATOL = RTOL = 1e-12


class JobProblem(Exception):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def require(condition, message, category='invalid_output'):
    if not condition:
        raise JobProblem(category, message)


def plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return value


def artifact(rel, root):
    path = Path(rel)
    expected = (OUT / root).resolve()
    full = (OUT / path).resolve()
    require(not path.is_absolute() and expected in full.parents, 'Artifact outside local ' + root, 'cache_error')
    return full


def checked_file(rel, fingerprint, root):
    full = artifact(rel, root)
    require(full.is_file() and sha_file(full) == fingerprint, 'Local artifact digest mismatch: ' + str(rel), 'cache_error')
    return full


def atomic_binary(rel, save, root):
    target = artifact(rel, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as stream:
            tmp = Path(stream.name)
            save(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return sha_file(target)


def save_estimator(rel, obj, root):
    return atomic_binary(rel, lambda stream: joblib.dump(obj, stream, compress=3, protocol=5), root)


def predict_scored(estimator, method, X):
    """Return default labels, binary score oriented toward spam, and its recorded name."""
    classes = list(estimator.classes_)
    require(len(classes) == 2 and set(classes) == {'ham', 'spam'}, 'Unexpected class ordering or membership')
    labels = np.asarray(estimator.predict(X))
    if method == 'NB':
        logp = estimator.predict_log_proba(X)
        scores = logp[:, classes.index('spam')] - logp[:, classes.index('ham')]
        name = 'log_P_spam_minus_log_P_ham'
    else:
        require(method in ('LR', 'SVM'), 'Unrecognized classifier')
        sign = 1 if classes[1] == 'spam' else -1
        scores = sign * np.asarray(estimator.decision_function(X))
        name = 'decision_function_oriented_to_spam'
    scores = np.asarray(scores, dtype=np.float64)
    require(labels.shape == scores.shape == (X.shape[0],), 'Prediction length or score shape mismatch')
    require(np.all(np.isin(labels, ['ham', 'spam'])) and np.isfinite(scores).all(), 'Invalid label or nonfinite score')
    nonzero = scores != 0
    require(np.array_equal(labels[nonzero] == 'spam', scores[nonzero] > 0), 'Default label disagrees with nonzero score')
    return labels, scores, name


def coverage_rows(feature_id, split, sample_ids, texts, vectorizer, matrix):
    """Count analyzer occurrences in the fitted vocabulary and return sample rows and the pooled summary."""
    mat = matrix.tocsr()
    require(len(sample_ids) == len(set(sample_ids)) == len(texts) == mat.shape[0], 'Coverage row identity mismatch')
    vocab = vectorizer.vocabulary_
    require(len(vocab) == mat.shape[1], 'Coverage vocabulary/column mismatch')
    require(np.all(mat.data != 0), 'Explicit sparse zeros in the feature matrix')
    analyzer = vectorizer.build_analyzer()
    lengths = np.diff(mat.indptr)
    rows = []
    for sid, text, nnz in zip(sample_ids, texts, lengths, strict=True):
        tokens = analyzer(text)
        total = len(tokens)
        hits = sum(token in vocab for token in tokens)
        rows.append(dict(feature_id=feature_id, split=split, sample_id=sid, hit_tokens=hits, total_tokens=total,
                         coverage=hits / total if total else None, reason='' if total else 'no_analyzer_tokens',
                         nnz=int(nnz), zero_vector=int(nnz == 0)))
    hits = sum(row['hit_tokens'] for row in rows)
    total = sum(row['total_tokens'] for row in rows)
    summary = dict(feature_id=feature_id, split=split, sample_count=len(rows), vocabulary_size=len(vocab),
                   matrix_rows=mat.shape[0], matrix_cols=mat.shape[1], nnz=int(mat.nnz),
                   zero_vectors=int(np.count_nonzero(lengths == 0)), hit_tokens=hits, total_tokens=total,
                   coverage=hits / total if total else None, reason='' if total else 'no_analyzer_tokens')
    return rows, summary


def emit_event(attempt_id, event, **details):
    event_dir = OUT / 'attempts' / attempt_id
    event_dir.mkdir(parents=True, exist_ok=True)
    with (event_dir / 'events.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps({'utc': utc(), 'event': event, **details}, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def tracked_fit(model, X, y, job, ctx, report):
    """The fit marker is emitted on entry to sklearn's actual fit implementation, after wrapper validation."""
    fit_code = inspect.unwrap(type(model).fit).__code__
    previous = sys.getprofile()
    entered = False
    returned = False
    check_limit = getattr(model, 'max_iter', None)
    def profiler(frame, event, arg):
        nonlocal entered
        if event == 'call' and frame.f_code is fit_code and frame.f_locals.get('self') is model:
            sys.setprofile(previous)
            require(datetime.now(timezone.utc).timestamp() < ctx['fit_cutoff'], '135-minute fit entry cutoff', 'deadline')
            entered = True
            report('fit_entered', max_iter=check_limit)
    require(datetime.now(timezone.utc).timestamp() < ctx['fit_cutoff'], '135-minute dispatch cutoff', 'deadline')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try:
            sys.setprofile(profiler)
            if y is None:
                model.fit(X)
            else:
                model.fit(X, y)
            returned = True
        finally:
            sys.setprofile(previous)
            items = [{'category': warn.category.__name__, 'message': str(warn.message)} for warn in captured]
            raw_iters = getattr(model, 'n_iter_', None)
            iters = [] if raw_iters is None else [int(i) for i in np.asarray(raw_iters).ravel()]
            if job['method'] not in ('LR', 'SVM'):
                convergence = 'not_applicable'
            elif not returned:
                convergence = 'fit_failed'
            elif not iters:
                convergence = 'missing_iterations'
            elif any(issubclass(warn.category, ConvergenceWarning) for warn in captured):
                convergence = 'warning'
            elif max(iters) >= check_limit:
                convergence = 'iteration_limit'
            else:
                convergence = 'passed'
            fit_info = dict(fit_entered=entered, fit_completed=returned, convergence_status=convergence,
                            iterations=iters, warnings=items, max_iter=check_limit)
            report('fit_outcome', **fit_info)
    require(entered and returned, 'No observed estimator fit entry/completion', 'fit_error')
    if convergence in ('warning', 'iteration_limit'):
        raise JobProblem('nonconvergence', 'Convergence check: ' + convergence)
    require(convergence in ('not_applicable', 'passed'), 'Missing convergence evidence', 'invalid_output')
    return fit_info


def make_classifier(method, param, max_iter):
    if method == 'NB':
        return MultinomialNB(alpha=param, force_alpha=True, fit_prior=True, class_prior=None)
    common = dict(C=param, penalty='l2', class_weight=None, fit_intercept=True, intercept_scaling=1,
                  tol=1e-4, random_state=42, max_iter=max_iter)
    if method == 'LR':
        return LogisticRegression(solver='liblinear', dual=False, **common)
    require(method == 'SVM', 'Unknown classifier method')
    return LinearSVC(loss='squared_hinge', dual='auto', **common)


def sample_fingerprint(ctx, sample_ids):
    return sha_json([[sid, ctx['data'][sid]['group_id'], ctx['data'][sid]['label'],
                      ctx['data'][sid]['text_sha256']] for sid in sample_ids])


def get_matrix(vectorizer, texts):
    mat = vectorizer.transform(texts).tocsr()
    mat.sort_indices()
    require(mat.dtype == np.float64 and np.isfinite(mat.data).all() and np.all(mat.data > 0),
            'Feature values must be finite positive nonzeros on a float64 CSR matrix')
    return mat


def vector_state(vectorizer):
    vocabulary = {term: int(column) for term, column in vectorizer.vocabulary_.items()}
    idf = np.asarray(vectorizer.idf_, dtype=np.float64).tolist()
    require(sorted(vocabulary.values()) == list(range(len(idf))) and np.isfinite(idf).all(), 'Invalid vocabulary or IDF')
    return vocabulary, idf


def save_with_retry(action, report):
    for number in range(2):
        try:
            return action()
        except (OSError, EOFError, pickle.UnpicklingError, JobProblem) as exc:
            if isinstance(exc, JobProblem) and exc.category != 'cache_error':
                raise
            if number:
                raise
            report('save_recovery_without_fit', exception=type(exc).__name__ + ': ' + str(exc))


def feature_task(job, ctx, report):
    seed, size, attempt = job['seed'], job['size'], job['attempt_id']
    tr = ctx['subsets'][(seed, size)]
    ev = ctx['e_ids']
    tr_texts, ev_texts = [[ctx['data'][sid]['text'] for sid in ids] for ids in (tr, ev)]
    cfg = dict(ctx['vectorizer'])
    cfg['ngram_range'] = tuple(cfg['ngram_range'])
    vectorizer = TfidfVectorizer(**cfg)
    tracked_fit(vectorizer, tr_texts, None, job, ctx, report)
    report('feature_transform')
    vocabulary, idf = vector_state(vectorizer)
    train_mat = get_matrix(vectorizer, tr_texts)
    e_mat = get_matrix(vectorizer, ev_texts)
    require(vector_state(vectorizer) == (vocabulary, idf), 'A transform mutated the fitted representation')
    df = np.bincount(train_mat.indices, minlength=train_mat.shape[1]).astype(int).tolist()
    require(np.all(np.array(df) >= 1) and np.all(np.array(df) <= size), 'Invalid training document frequency')
    require(np.allclose(idf, 1 + np.log((1 + size) / (1 + np.asarray(df))), atol=ATOL, rtol=RTOL),
            'IDF is inconsistent with the training document frequencies')
    binding = dict(attempt_id=attempt, seed=seed, size=size, training_sha256=sha_json(tr),
                   training_data_sha256=sample_fingerprint(ctx, tr), analyzer_sha256=sha_json(ctx['vectorizer']),
                   versions_sha256=sha_json(ctx['versions']), vocabulary_sha256=sha_json(vocabulary), idf_sha256=sha_json(idf))
    key = sha_json(binding)
    fid = f's{seed}-n{size}-{attempt}-{key[:16]}'
    prefix = 'features/' + attempt + '/'
    matrix_items = [('train', train_mat, tr, tr_texts), ('E', e_mat, ev, ev_texts)]
    sample_rows, summaries = [], []
    for split, mat, ids, texts in matrix_items:
        rows, summary = coverage_rows(fid, split, ids, texts, vectorizer, mat)
        sample_rows.extend(rows)
        summaries.append(summary)

    def persist():
        report('feature_save')
        vp = prefix + 'vectorizer.joblib'
        vsha = save_estimator(vp, vectorizer, 'features')
        matrices = {}
        for split, mat, _, _ in matrix_items:
            path = prefix + split + '.npz'
            fingerprint = atomic_binary(path, lambda dest: sparse.save_npz(dest, mat, compressed=True), 'features')
            matrices[split] = dict(path=path, sha256=fingerprint, shape=list(mat.shape), nnz=int(mat.nnz),
                                   zero_vectors=int(np.count_nonzero(np.diff(mat.indptr) == 0)))
        coverage = {}
        for name, rows, fields in [('samples', sample_rows, COVERAGE_FIELDS), ('summary', summaries, SUMMARY_FIELDS)]:
            path = prefix + 'coverage-' + name + '.csv'
            write_csv(path, rows, fields)
            coverage[name] = dict(path=path, sha256=sha_file(path), temporary_shard=True,
                                  canonical_path='features/coverage-' + name + '.csv', feature_id=fid,
                                  splits=['train', 'E'], key=['feature_id', 'split'] + (['sample_id'] if name == 'samples' else []))
        metadata_path = prefix + 'metadata.json'
        metadata = dict(feature_id=fid, feature_cache_key_sha256=key, binding=binding,
                        analyzer_config=ctx['vectorizer'], effective_parameters=plain(vectorizer.get_params()),
                        versions=ctx['versions'], vocabulary=vocabulary, idf=idf, document_frequency=df,
                        train_sample_ids=tr, e_sample_ids=ev, e_data_sha256=sample_fingerprint(ctx, ev), matrices=matrices,
                        vectorizer_path=vp, vectorizer_sha256=vsha, coverage=coverage)
        write_json(metadata_path, metadata)
        result = dict(**binding, feature_id=fid, feature_cache_key_sha256=key, vectorizer_path=vp, vectorizer_sha256=vsha,
                      metadata_path=metadata_path, metadata_sha256=sha_file(metadata_path),
                      train_matrix_path=matrices['train']['path'], train_matrix_sha256=matrices['train']['sha256'],
                      e_matrix_path=matrices['E']['path'], e_matrix_sha256=matrices['E']['sha256'])
        report('feature_readback')
        checked_feature(result, ctx, tr, ev)
        return result
    return save_with_retry(persist, report)


def checked_feature(feature, ctx, tr, ev):
    """Verify the local provenance chain before deserializing any fitted representation or matrix."""
    path = checked_file(feature['metadata_path'], feature['metadata_sha256'], 'features')
    m = read_json(path)
    b = m['binding']
    require(sha_json(b) == m['feature_cache_key_sha256'] == feature['feature_cache_key_sha256'] and
            all(str(feature[k]) == str(v) for k, v in b.items()), 'Feature metadata binding mismatch', 'cache_error')
    require(m['feature_id'] == feature['feature_id'] == f"s{b['seed']}-n{b['size']}-{b['attempt_id']}-{sha_json(b)[:16]}",
            'Feature identity mismatch', 'cache_error')
    require(b['training_sha256'] == sha_json(tr) and b['training_data_sha256'] == sample_fingerprint(ctx, tr) and
            b['analyzer_sha256'] == sha_json(ctx['vectorizer']) and b['versions_sha256'] == sha_json(ctx['versions']) and
            b['vocabulary_sha256'] == sha_json(m['vocabulary']) and b['idf_sha256'] == sha_json(m['idf']) and
            m['train_sample_ids'] == tr and m['e_sample_ids'] == ev and m['e_data_sha256'] == sample_fingerprint(ctx, ev) and
            m['versions'] == ctx['versions'] and m['analyzer_config'] == ctx['vectorizer'],
            'Feature data, environment or vocabulary binding mismatch', 'cache_error')
    require(m['vectorizer_path'] == feature['vectorizer_path'] and m['vectorizer_sha256'] == feature['vectorizer_sha256'],
            'Vectorizer index does not match metadata', 'cache_error')
    v = joblib.load(checked_file(m['vectorizer_path'], m['vectorizer_sha256'], 'features'))
    require(type(v) is TfidfVectorizer and vector_state(v) == (m['vocabulary'], m['idf']) and
            plain(v.get_params()) == m['effective_parameters'], 'Loaded vectorizer differs from saved state', 'cache_error')
    mats = {}
    for name, prefix, n in [('train', 'train', len(tr)), ('E', 'e', len(ev))]:
        record = m['matrices'][name]
        require(record['path'] == feature[prefix + '_matrix_path'] and record['sha256'] == feature[prefix + '_matrix_sha256'],
                'Matrix index differs from metadata', 'cache_error')
        mat = sparse.load_npz(checked_file(record['path'], record['sha256'], 'features')).tocsr()
        require(list(mat.shape) == record['shape'] == [n, len(m['vocabulary'])] and mat.nnz == record['nnz'] and
                np.isfinite(mat.data).all(), 'Loaded matrix shape/count mismatch', 'cache_error')
        mats[name] = mat
    return v, mats['train'], mats['E']


def score_rows(run_id, split, method, estimator, mat, ctx, ids):
    labels, scores, name = predict_scored(estimator, method, mat)
    rows = [dict(run_id=run_id, split=split, sample_id=sid, group_id=ctx['data'][sid]['group_id'],
                 y_true=ctx['data'][sid]['label'], y_pred=str(label), score=float(score), score_name=name)
            for sid, label, score in zip(ids, labels, scores, strict=True)]
    zeros = [{k: r[k] for k in ('sample_id', 'y_true', 'y_pred')} for r in rows if r['score'] == 0]
    return rows, dict(nonzero_count=len(rows) - len(zeros), nonzero_mismatches=0, exact_zero_count=len(zeros),
                      exact_zero_outputs=zeros), name


def classifier_task(job, ctx, report):
    seed, size, method, param = (job[k] for k in ('seed', 'size', 'method', 'param'))
    tr, ev = ctx['subsets'][(seed, size)], ctx['e_ids']
    feature = job['feature']
    run_id, attempt = job['run_id'], job['attempt_id']
    report('feature_cache_read')
    _, train_mat, e_mat = checked_feature(feature, ctx, tr, ev)
    model = make_classifier(method, param, job['max_iter'])
    parameters = plain(model.get_params(deep=False))
    fit = tracked_fit(model, train_mat, [ctx['data'][sid]['label'] for sid in tr], job, ctx, report)
    report('default_predictions')
    train_rows, train_direction, score_name = score_rows(run_id, 'train', method, model, train_mat, ctx, tr)
    e_rows, e_direction, e_name = score_rows(run_id, 'E', method, model, e_mat, ctx, ev)
    require(score_name == e_name, 'Score type changed between splits')
    macro = float(f1_score([r['y_true'] for r in e_rows], [r['y_pred'] for r in e_rows],
                          labels=['ham', 'spam'], average='macro', zero_division=0))
    binding = dict(run_id=run_id, attempt_id=attempt, feature_id=feature['feature_id'],
                   feature_cache_key_sha256=feature['feature_cache_key_sha256'], vectorizer_sha256=feature['vectorizer_sha256'],
                   training_sha256=feature['training_sha256'], training_data_sha256=feature['training_data_sha256'],
                   versions_sha256=feature['versions_sha256'], parameters_sha256=sha_json(parameters))
    key = sha_json(binding)
    prefix = 'models/' + attempt + '/'
    ep, pp, mp = prefix + 'estimator.joblib', prefix + 'predictions.csv', prefix + 'metadata.json'

    def persist():
        report('model_save')
        model_sha = save_estimator(ep, model, 'models')
        write_csv(pp, train_rows + e_rows, PREDICTION_FIELDS)
        pred_sha = sha_file(pp)
        report('E_serialized_replay')
        require(model_sha == sha_file(ep) and pred_sha == sha_file(pp), 'Saved local shard digest mismatch', 'cache_error')
        restored = joblib.load(checked_file(ep, model_sha, 'models'))
        require(type(restored) is type(model) and plain(restored.get_params(deep=False)) == parameters and
                plain(restored.classes_) == plain(model.classes_), 'Reloaded estimator differs', 'cache_error')
        reload_v, _, saved_e_mat = checked_feature(feature, ctx, tr, ev)
        reread_e = get_matrix(reload_v, [ctx['data'][sid]['text'] for sid in ev])
        require((reread_e != saved_e_mat).nnz == 0, 'Replayed E matrix differs from original', 'cache_error')
        labels, scores, replay_name = predict_scored(restored, method, reread_e)
        on_disk = read_csv(pp)
        persisted = [r for r in on_disk if r['split'] == 'E']
        require(len(on_disk) == len(tr) + len(ev) and [r['sample_id'] for r in persisted] == ev and
                [r['sample_id'] for r in on_disk if r['split'] == 'train'] == tr, 'Saved prediction identity mismatch', 'cache_error')
        require(all(r['group_id'] == ctx['data'][r['sample_id']]['group_id'] and r['y_true'] == ctx['data'][r['sample_id']]['label']
                    and r['run_id'] == run_id and r['score_name'] == score_name for r in on_disk),
                'Saved predictions have incorrect identity, group, truth or score kind', 'cache_error')
        original = np.asarray([float(r['score']) for r in persisted], dtype=np.float64)
        saved_labels = [r['y_pred'] for r in persisted]
        match = np.isclose(scores, original, atol=ATOL, rtol=RTOL, equal_nan=False)
        require(np.isfinite(original).all() and np.isfinite(scores).all() and np.array_equal(labels, saved_labels) and
                np.all(match) and score_name == replay_name, 'Default labels or scores failed E replay', 'cache_error')
        diff = np.abs(scores - original)
        replay = dict(status='passed', split='E', sample_count=len(ev), sample_ids_sha256=sha_json(ev),
                      e_data_sha256=sample_fingerprint(ctx, ev), labels_match=True, score_mismatches=0,
                      nonzero_direction_mismatches=0, scores_finite=True, scores_match=True, abs_tol=ATOL, rel_tol=RTOL,
                      max_abs_score_difference=float(diff.max()), shared_matrix_exact=True, cache_binding_match=True,
                      expected_labels_sha256=sha_json(saved_labels), actual_labels_sha256=sha_json(labels.tolist()),
                      expected_scores_sha256=sha_json(original.tolist()), actual_scores_sha256=sha_json(scores.tolist()),
                      model_sha256=model_sha, vectorizer_sha256=feature['vectorizer_sha256'],
                      model_cache_key_sha256=key, feature_cache_key_sha256=feature['feature_cache_key_sha256'],
                      parameters_sha256=binding['parameters_sha256'], checked_utc=utc())
        metadata = dict(run_id=run_id, model_id=run_id, attempt_id=attempt, seed=seed, size=size, method=method, param=param,
                        binding=binding, model_cache_key_sha256=key, model_path=ep, model_sha256=model_sha,
                        parameters=parameters, classes=plain(model.classes_), score_name=score_name, fit=fit,
                        direction_checks={'train': train_direction, 'E': e_direction}, predictions_path=pp,
                        predictions_sha256=pred_sha, prediction_counts={'train': len(tr), 'E': len(ev)},
                        e_macro_f1=macro, replay=replay)
        write_json(mp, metadata)
        return dict(run_id=run_id, model_id=run_id, seed=seed, size=size, method=method, param=param,
                    attempt_id=attempt, feature_id=feature['feature_id'], valid=1, score_name=score_name,
                    model_path=ep, model_sha256=model_sha, priority=job['priority'], metadata_path=mp,
                    metadata_sha256=sha_file(mp), model_cache_key_sha256=key, parameters_sha256=binding['parameters_sha256'],
                    e_macro_f1=macro, replay_status='passed', reason='')
    return save_with_retry(persist, report)


def worker_loop(conn, ctx):
    """One worker, one job at a time. The watchdog also enforces the limit if the controller disappears."""
    require(sys.dont_write_bytecode and all(sha_file(k) == v for k, v in ctx['code_sha256'].items()),
            'Worker interpreter flag or frozen implementation digest differs')
    with threadpool_limits(limits=1):
        conn.send('ready')
        while True:
            try:
                job = conn.recv()
            except EOFError:
                break
            if job is None:
                break
            timer = threading.Timer(max(0, job['monotonic_deadline'] - time.monotonic()), os._exit, args=(124,))
            timer.daemon = True
            timer.start()
            def report(event, **values):
                emit_event(job['attempt_id'], event, **values)
            try:
                report('worker_started')
                fn = feature_task if job['kind'] == 'feature' else classifier_task
                value = fn(job, ctx, report)
                result = {'status': 'succeeded', 'category': '', 'exception': '', 'value': value}
            except Exception as exc:
                result = dict(status='failed', category=getattr(exc, 'category', 'job_error'),
                              exception=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc(), value=None)
            result.update(attempt_id=job['attempt_id'], run_id=job['run_id'], finished_utc=utc(),
                          elapsed_monotonic_seconds=time.monotonic() - (job['monotonic_deadline'] - 120))
            try:
                write_json('attempts/' + job['attempt_id'] + '/result.json', result)
                conn.send(result)
            finally:
                timer.cancel()
    conn.close()
