"""Serial development controller for a new, isolated reproduction of sms-formal-001."""

import csv
import hashlib
import importlib.metadata
import io
import json
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from development_worker import (
    CANDIDATE_FIELDS, COVERAGE_FIELDS, FEATURE_FIELDS, PREDICTION_FIELDS, SUMMARY_FIELDS,
    JobProblem, artifact, checked_feature, checked_file, coverage_rows, predict_scored, require,
)
from support import DESIGN, OUT, load_development, read_csv, read_json, sha_file, sha_json, utc, write_csv, write_json


SEEDS = [20261120, 20261121, 20261122]
QUOTAS = {160: (140, 20), 800: (700, 100), 2000: (1750, 250)}
ORDER = {'NB': [1, .1, .01], 'LR': [.1, 1, 10], 'SVM': [.1, 1, 10]}
VERSIONS = {'python': '3.12.4', 'scikit-learn': '1.4.2', 'numpy': '1.26.4', 'scipy': '1.13.1',
            'joblib': '1.4.2', 'threadpoolctl': '2.2.0'}
LIMITS = dict(classifier_normal=81, classifier_slots=87, pre_r_same_parameter_refits=3,
              classifier_failure_retries=3, feature_normal=9, feature_extra=3, feature_total=12,
              retries_per_failure=1, job_seconds=120, serial=True, wall_minutes=180, inventory_minute=90,
              stop_new_fit_minute=135, latest_r_start_minute=145, verification_reserve_minute=160)
ATTEMPT_FIELDS = ('sequence attempt_id run_id kind purpose seed size method param priority feature_id '
                  'dispatched_utc deadline_utc fit_entered fit_entered_utc fit_completed finished_utc '
                  'elapsed_seconds elapsed_wall_seconds controller_observed_utc phase status category convergence_status max_iter iterations warnings '
                  'exception retry_of retry_disposition valid adopted_attempt_id').split()
REPLAY_FIELDS = ('run_id attempt_id feature_id status sample_count model_sha256 vectorizer_sha256 '
                 'model_cache_key_sha256 feature_cache_key_sha256 labels_match scores_match scores_finite '
                 'score_mismatches abs_tol rel_tol max_abs_score_difference shared_matrix_exact '
                 'cache_binding_match sample_ids_sha256 expected_labels_sha256 actual_labels_sha256 '
                 'expected_scores_sha256 actual_scores_sha256 checked_utc').split()


def instant(stamp):
    value = datetime.fromisoformat(stamp)
    require(value.utcoffset() is not None, 'Timezone missing from archived time')
    return value


@contextmanager
def controller_lock(name='development-writer.lock'):
    """The OS releases the exclusive writer lock if the controller is interrupted."""
    path = OUT / name
    with path.open('a+b') as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def freeze_inputs():
    p = read_json('protocol.json')
    gate = read_json('isolation-readback.json')
    require(p['research_design_sha256'] == sha_file(DESIGN) and p['design_version'] == '1.2.2',
            'The local research design differs from the verified protocol')
    require(gate['status'] == 'passed' and gate['r'] == 'sealed' and gate['metadata_only'] is True,
            'Persisted pre-fit isolation gate has not passed')
    require({'protocol.json', 'membership.csv', 'subsets.csv', 'isolation.json'} <= set(gate['sha256']),
            'Isolation readback lacks mandatory frozen inputs')
    for rel, digest in gate['sha256'].items():
        path = (OUT / rel).resolve()
        require(OUT in path.parents and sha_file(path) == digest, 'Changed isolation input: ' + rel)
    require(p['seeds'] == SEEDS and p['sizes'] == list(QUOTAS) and p['candidate_order'] == ORDER and
            p['limits'] == LIMITS and p['solver_seed'] == 42, 'Grid or budget differs from v1.2.2')
    require(all(p['versions'].get(k) == v for k, v in VERSIONS.items()), 'Frozen dependency version mismatch')
    for name, ver in p['versions'].items():
        actual = platform.python_version() if name == 'python' else importlib.metadata.version(name)
        require(actual == ver, 'Actual installed version mismatch: ' + name)
    require(sys.dont_write_bytecode, 'Use the -B interpreter flag')
    require({'development.py', 'development_worker.py', 'support.py'} <= set(p['code_sha256']),
            'Protocol did not freeze all development implementation files')
    for name, digest in p['code_sha256'].items():
        path = (OUT / name).resolve()
        require(OUT in path.parents and path.suffix == '.py' and sha_file(path) == digest, 'Changed frozen code: ' + name)
    inputs = {'isolation-readback.json': sha_file('isolation-readback.json'),
              **gate['sha256']}
    state = dict(protocol_sha256=inputs['protocol.json'], start_utc=p['start_utc'], input_sha256=inputs,
                 code_sha256=p['code_sha256'], versions_sha256=sha_json(p['versions']))
    existing = OUT / 'development-inputs.json'
    if existing.exists():
        require(read_json(existing) == state, 'Development snapshot differs from the original; archive preserved')
    else:
        reserved = ['attempts', 'features', 'models', 'attempts.csv', 'candidates.csv', 'development-predictions.csv',
                    'development-readback.json']
        require(not any((OUT / n).exists() for n in reserved), 'Development outputs exist without their original snapshot')
        write_json(existing, state)
    return p, state


def load_context(protocol):
    members = [r for r in read_csv('membership.csv') if r['is_representative'] == '1' and r['role'] in ('T', 'E')]
    members.sort(key=lambda row: int(row['original_line']))
    by_id = {r['sample_id']: r for r in members}
    e_ids = [r['sample_id'] for r in members if r['role'] == 'E']
    training = [r for r in members if r['role'] == 'T']
    require(len(by_id) == len(members) == 4142 and len(training) == 3542 and len(e_ids) == 600 and
            Counter(by_id[s]['label'] for s in e_ids) == {'ham': 527, 'spam': 73}, 'Development representative identities')
    subset_records = defaultdict(list)
    for item in read_csv('subsets.csv'):
        key = (int(item['seed']), int(item['size']))
        subset_records[key].append(item)
    require(set(subset_records) == {(s, n) for s in SEEDS for n in QUOTAS}, 'Missing or additional subset')
    subsets = {}
    for seed in SEEDS:
        def order(row):
            key = f"sms-formal-v1|{seed}|{row['label']}|{row['group_id']}".encode('utf-8')
            return hashlib.sha256(key).hexdigest(), int(row['original_line'])
        by_label = {y: sorted((r for r in training if r['label'] == y), key=order) for y in ('ham', 'spam')}
        for size, (n_ham, n_spam) in QUOTAS.items():
            items = sorted(subset_records[(seed, size)], key=lambda r: int(r['position']))
            expected = sorted(by_label['ham'][:n_ham] + by_label['spam'][:n_spam], key=lambda r: int(r['original_line']))
            ids = [r['sample_id'] for r in items]
            require([int(r['position']) for r in items] == list(range(1, size + 1)) and len(set(ids)) == size and
                    [(r['sample_id'], r['group_id'], r['label']) for r in items] ==
                    [(r['sample_id'], r['group_id'], r['label']) for r in expected], 'Frozen training membership/order differs')
            subsets[(seed, size)] = ids
    requested = sorted(set(e_ids).union(*subsets.values()), key=lambda s: int(by_id[s]['original_line']))
    values = load_development(requested)
    require(set(values) == set(requested), 'Development reader did not return exactly requested identities')
    data = {}
    for sid in requested:
        label, text = values[sid]
        row = by_id[sid]
        require(label == row['label'] and hashlib.sha256(text.encode('utf-8')).hexdigest() == row['text_sha256'],
                'Development reader content mismatch: ' + sid)
        data[sid] = dict(label=label, text=text, group_id=row['group_id'], text_sha256=row['text_sha256'])
    start = instant(protocol['start_utc']).timestamp()
    return dict(data=data, subsets=subsets, e_ids=e_ids, vectorizer=protocol['vectorizer'], versions=protocol['versions'],
                code_sha256={k: protocol['code_sha256'][k] for k in ('development.py', 'development_worker.py', 'support.py')},
                start_epoch=start, fit_cutoff=start + 135 * 60)


def run_worker(connection, context):
    import development_worker
    # The parent sets BLAS limits before this process imports NumPy/SciPy. In the original
    # worker limit OpenMP at runtime only: threadpoolctl 2.2 cannot inspect ILP64 wheel symbols.
    require(all(os.environ.get(name) == '1' for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'OMP_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')), 'Single-thread launch settings missing')
    development_worker.threadpool_limits = partial(development_worker.threadpool_limits, user_api='openmp')
    development_worker.worker_loop(connection, context)


class SerialWorker:
    def __init__(self, ctx):
        self.ctx = ctx
        self.proc = None
        self.conn = None

    def ready(self):
        if self.proc is not None and self.proc.is_alive():
            return
        self.stop(force=True)
        context = mp.get_context('spawn')
        self.conn, child = context.Pipe()
        self.proc = context.Process(target=run_worker, args=(child, self.ctx), daemon=True)
        try:
            self.proc.start()
        finally:
            child.close()
        if not self.conn.poll(45) or self.conn.recv() != 'ready':
            self.stop(force=True)
            raise RuntimeError('Serial worker initialization failed before any job assignment')

    def stop(self, force=False):
        if self.proc is not None and self.proc.pid is not None:
            if self.proc.is_alive() and not force:
                try:
                    self.conn.send(None)
                except (EOFError, OSError):
                    pass
                self.proc.join(3)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(3)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join()
        if self.conn is not None:
            self.conn.close()
        self.conn = self.proc = None


def events_for(attempt_id):
    path = OUT / 'attempts' / attempt_id / 'events.jsonl'
    if not path.exists():
        return []
    data = path.read_text(encoding='utf-8')
    lines = data.splitlines(keepends=True)
    events = []
    for i, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            # Only a final, torn write can be attributable to a killed job.
            if i + 1 != len(lines) or line.endswith('\n'):
                raise
    return events


def json_field(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


class Journal:
    def __init__(self, state_sha):
        self.state_sha = state_sha
        self.jobs = []
        self.decisions = {}
        self.results = {}
        self.rows = {}
        root = OUT / 'attempts'
        if root.exists():
            for directory in root.iterdir():
                require(directory.is_dir() and (directory / 'dispatch.json').is_file(), 'Unidentified partial dispatch directory')
                job = read_json(directory / 'dispatch.json')
                require(job['attempt_id'] == directory.name and job['input_state_sha256'] == state_sha,
                        'Previous dispatch is bound to different inputs')
                self.jobs.append(job)
            self.jobs.sort(key=lambda x: x['sequence'])
            require([j['sequence'] for j in self.jobs] == list(range(1, len(self.jobs) + 1)), 'Dispatch sequence discontinuity')
            for job in self.jobs:
                aid = job['attempt_id']
                decision = OUT / 'attempts' / aid / 'decision.json'
                self.decisions[aid] = read_json(decision) if decision.exists() else {}
                self.recover_result(job)
                self.snapshot(job)
            self.flush()

    def recover_result(self, job):
        aid = job['attempt_id']
        directory = OUT / 'attempts' / aid
        override = directory / 'controller-outcome.json'
        original = directory / 'result.json'
        result = None
        if override.exists():
            result = read_json(override)
        else:
            # A former worker can still be finishing its last dispatch after a controller crash.
            limit = instant(job['deadline_utc']).timestamp()
            while not original.exists() and time.time() < limit:
                time.sleep(min(.25, max(0, limit - time.time())))
            if original.exists():
                result = read_json(original)
            if result is None or instant(result['finished_utc']).timestamp() > limit:
                result = dict(attempt_id=aid, run_id=job['run_id'], status='failed', category='interrupted',
                              exception='No completed result within the original dispatch window', value=None,
                              finished_utc=job['deadline_utc'])
                write_json(override, result)
        require(result['attempt_id'] == aid and result['run_id'] == job['run_id'], 'Recovered result identity differs')
        self.results[aid] = result

    def snapshot(self, job):
        aid = job['attempt_id']
        result = self.results.get(aid, {})
        decision = self.decisions.get(aid, {})
        events = events_for(aid)
        entries = [e for e in events if e['event'] == 'fit_entered']
        require(len(entries) <= 1, 'One dispatch entered fit more than once')
        fit = next((e for e in reversed(events) if e['event'] == 'fit_outcome'), {})
        value = result.get('value') or {}
        finish = result.get('finished_utc', '')
        row = {k: job.get(k, '') for k in ATTEMPT_FIELDS}
        wall = (instant(finish) - instant(job['dispatched_utc'])).total_seconds() if finish else ''
        row.update(feature_id=value.get('feature_id') or job.get('feature_id', ''), fit_entered=int(bool(entries)),
                   fit_entered_utc=entries[0]['utc'] if entries else '', fit_completed=int(bool(fit.get('fit_completed'))),
                   finished_utc=finish, elapsed_seconds=result.get('elapsed_monotonic_seconds', wall), elapsed_wall_seconds=wall,
                   controller_observed_utc=result.get('controller_observed_utc', ''),
                   phase=events[-1]['event'] if events else 'dispatched', status=result.get('status', 'dispatched'),
                   category=result.get('category', ''), convergence_status=fit.get('convergence_status', 'not_applicable' if
                   job['method'] in ('NB', 'TFIDF') else 'not_checked'), iterations=json_field(fit.get('iterations', [])),
                   warnings=json_field(fit.get('warnings', [])), exception=result.get('exception', ''),
                   retry_disposition=decision.get('retry_disposition', ''), valid=int(bool(value) and not decision.get('invalidated')),
                   adopted_attempt_id=decision.get('adopted_attempt_id', ''))
        if decision.get('invalidated'):
            row['exception'] = decision['invalidated']
            row['category'] = 'cache_error'
        self.rows[aid] = row

    def decide(self, job, **changes):
        aid = job['attempt_id']
        decision = {**self.decisions.get(aid, {}), **changes}
        if decision != self.decisions.get(aid):
            write_json(f'attempts/{aid}/decision.json', decision)
            self.decisions[aid] = decision
            self.snapshot(job)

    def flush(self):
        write_csv('attempts.csv', [self.rows[j['attempt_id']] for j in self.jobs], ATTEMPT_FIELDS)

    def budgets(self):
        values = {}
        for kind, maximum in [('feature', 12), ('classifier', 87)]:
            jobs = [j for j in self.jobs if j['kind'] == kind]
            counts = Counter(j['purpose'] for j in jobs)
            values[kind] = dict(dispatched=len(jobs), fit_entered=sum(int(self.rows[j['attempt_id']]['fit_entered']) for j in jobs),
                                initial=counts['initial'], retry=counts['retry'], cache_repair=counts['cache_repair'], limit=maximum)
        return values

    def allowance(self, kind, purpose, last, cutoff):
        if time.time() >= cutoff:
            return '135_minute_no_new_fit'
        counts = self.budgets()[kind]
        if counts['dispatched'] >= counts['limit']:
            return 'all_' + kind + '_slots_used'
        if purpose == 'initial' and counts['initial'] >= (9 if kind == 'feature' else 81):
            return 'initial_slots_used'
        if kind == 'feature' and purpose != 'initial' and counts['retry'] + counts['cache_repair'] >= 3:
            return 'feature_extra_slots_used'
        if kind == 'classifier' and purpose != 'initial' and counts[purpose] >= 3:
            return 'classifier_' + purpose + '_slots_used'
        if purpose == 'retry' and (last['purpose'] == 'retry' or any(j['retry_of'] == last['attempt_id'] and
                                                                           j['purpose'] == 'retry' for j in self.jobs)):
            return 'one_failure_retry_already_used'
        return ''

    def dispatch(self, base, purpose, previous, worker, cutoff):
        aid = ('F' if base['kind'] == 'feature' else 'C') + f"{1 + sum(j['kind'] == base['kind'] for j in self.jobs):03d}"
        worker.ready()
        reason = self.allowance(base['kind'], purpose, previous, cutoff)
        if reason:
            return None, reason
        started = datetime.now(timezone.utc)
        clock_start = time.monotonic()
        if started.timestamp() >= cutoff:
            return None, '135_minute_no_new_fit'
        job = dict(**base, attempt_id=aid, sequence=len(self.jobs) + 1, purpose=purpose,
                   retry_of=previous['attempt_id'] if previous else '', dispatched_utc=started.isoformat(),
                   deadline_utc=(started + timedelta(seconds=120)).isoformat(), input_state_sha256=self.state_sha)
        require(not (OUT / 'attempts' / aid).exists(), 'Dispatch identifier already exists')
        write_json(f'attempts/{aid}/dispatch.json', job)  # Durable charge occurs before the worker receives the job.
        self.jobs.append(job)
        self.snapshot(job)
        self.flush()
        if previous:
            self.decide(previous, retry_disposition=purpose + '_dispatched:' + aid)
        deadline = clock_start + 120
        outcome = None
        error = ''
        try:
            worker.conn.send({**job, 'monotonic_deadline': deadline})
            if worker.conn.poll(max(0, deadline - time.monotonic())):
                outcome = worker.conn.recv()
        except (EOFError, BrokenPipeError, OSError) as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        if outcome is None or instant(outcome['finished_utc']) > instant(job['deadline_utc']):
            worker.stop(force=True)
            # If the pipe failed after a successful durable commit, prefer the authentic within-window result.
            original = OUT / 'attempts' / aid / 'result.json'
            if original.exists():
                saved = read_json(original)
                if instant(saved['finished_utc']) <= instant(job['deadline_utc']):
                    outcome = saved
            if outcome is None or instant(outcome['finished_utc']) > instant(job['deadline_utc']):
                ended = min(datetime.now(timezone.utc), instant(job['deadline_utc']))
                timed_out = time.monotonic() >= deadline
                outcome = dict(status='failed', category='timeout' if timed_out else 'worker_exit',
                               exception=('120-second hard deadline' if timed_out else 'Worker ended before returning') +
                                         (' (' + error + ')' if error else ''), value=None, attempt_id=aid,
                               run_id=job['run_id'], finished_utc=ended.isoformat(),
                               controller_observed_utc=utc())
                write_json(f'attempts/{aid}/controller-outcome.json', outcome)
        require(outcome['attempt_id'] == aid and outcome['run_id'] == job['run_id'], 'Worker returned another dispatch')
        self.results[aid] = outcome
        self.snapshot(job)
        self.flush()
        return job, ''


def canonical_coverage_digest(details, fields):
    path = artifact(details['canonical_path'], 'features')
    if not path.exists():
        return None
    digest = hashlib.sha256()
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    def consume():
        digest.update(buf.getvalue().encode('utf-8'))
        buf.seek(0)
        buf.truncate(0)
    writer.writeheader()
    consume()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            return None
        for row in reader:
            if row['feature_id'] == details['feature_id'] and row['split'] in details['splits']:
                writer.writerow(row)
                consume()
    return digest.hexdigest()


def coverage_source(details, fields):
    path = artifact(details['path'], 'features')
    if path.is_file() and sha_file(path) == details['sha256']:
        return details['path'], details['sha256'], 'features', None
    if canonical_coverage_digest(details, fields) == details['sha256']:
        return details['canonical_path'], details['sha256'], 'features', details
    raise JobProblem('coverage_missing', 'The original coverage segment is unavailable: ' + details['path'])


def recover_coverage(feature, metadata, ctx):
    """Only pre-lock. Recreate a missing file from its original saved representation and require its original bytes."""
    tr, ev = ctx['subsets'][(feature['seed'], feature['size'])], ctx['e_ids']
    vectorizer, train_mat, e_mat = checked_feature(feature, ctx, tr, ev)
    rows, summaries = [], []
    for split, ids, matrix in [('train', tr, train_mat), ('E', ev, e_mat)]:
        items, summary = coverage_rows(feature['feature_id'], split, ids, [ctx['data'][s]['text'] for s in ids], vectorizer, matrix)
        rows.extend(items)
        summaries.append(summary)
    for name, items, fields in [('samples', rows, COVERAGE_FIELDS), ('summary', summaries, SUMMARY_FIELDS)]:
        details = metadata['coverage'][name]
        try:
            coverage_source(details, fields)
        except JobProblem as exc:
            if exc.category != 'coverage_missing':
                raise
            write_csv(details['path'], items, fields)
            require(sha_file(details['path']) == details['sha256'], 'Regenerated coverage differs from original', 'invalid_output')


def retire_coverage(features):
    """Retire only the temporary feature-local files, after verifying their complete canonical train/E segments."""
    for feature in features:
        meta = read_json(checked_file(feature['metadata_path'], feature['metadata_sha256'], 'features'))
        for name, fields in [('samples', COVERAGE_FIELDS), ('summary', SUMMARY_FIELDS)]:
            details = meta['coverage'][name]
            require(details['temporary_shard'] is True and details['feature_id'] == feature['feature_id'] and
                    canonical_coverage_digest(details, fields) == details['sha256'], 'Merged coverage segment failed readback')
            path = artifact(details['path'], 'features')
            require(path.parent == OUT / 'features' / feature['attempt_id'] and path.name == 'coverage-' + name + '.csv',
                    'Temporary coverage path is not the expected attempt-local file')
            if path.exists():
                checked_file(details['path'], details['sha256'], 'features').unlink()


def validate_value(row, kind, ctx=None):
    root = 'features' if kind == 'feature' else 'models'
    meta = read_json(checked_file(row['metadata_path'], row['metadata_sha256'], root))
    if kind == 'feature':
        checked_file(row['vectorizer_path'], row['vectorizer_sha256'], root)
        for name, details in meta['matrices'].items():
            checked_file(details['path'], details['sha256'], root)
        for name, fields in [('samples', COVERAGE_FIELDS), ('summary', SUMMARY_FIELDS)]:
            try:
                coverage_source(meta['coverage'][name], fields)
            except JobProblem as exc:
                if ctx is None or exc.category != 'coverage_missing':
                    raise
                recover_coverage(row, meta, ctx)
        require(sha_json(meta['binding']) == row['feature_cache_key_sha256'] == meta['feature_cache_key_sha256'] and
                meta['feature_id'] == row['feature_id'], 'Persisted feature binding mismatch', 'cache_error')
    else:
        checked_file(row['model_path'], row['model_sha256'], root)
        checked_file(meta['predictions_path'], meta['predictions_sha256'], root)
        replay = meta['replay']
        require(sha_json(meta['binding']) == row['model_cache_key_sha256'] == replay['model_cache_key_sha256'] and
                replay['model_sha256'] == row['model_sha256'] and meta['run_id'] == row['run_id'] and
                replay['status'] == 'passed' and replay['labels_match'] and replay['scores_match'] and replay['scores_finite'] and
                replay['sample_count'] == 600 and replay['abs_tol'] == replay['rel_tol'] == 1e-12,
                'Persisted model replay binding mismatch', 'cache_error')
    return meta


def obtain(plan, journal, worker, ctx):
    history = [j for j in journal.jobs if j['run_id'] == plan['run_id']]
    while True:
        previous = history[-1] if history else None
        purpose, reason = 'initial', ''
        if previous:
            aid = previous['attempt_id']
            result = journal.results[aid]
            value = result['value']
            row = journal.rows[aid]
            if value and not journal.decisions.get(aid, {}).get('invalidated'):
                try:
                    if plan['kind'] == 'classifier':
                        require(value['feature_id'] == plan['feature_id'], 'Feature cache was genuinely rebuilt', 'cache_error')
                    validate_value(value, plan['kind'], ctx)
                except (OSError, ValueError, KeyError, JobProblem) as exc:
                    journal.decide(previous, invalidated=type(exc).__name__ + ': ' + str(exc))
                else:
                    for old in history:
                        journal.decide(old, adopted_attempt_id=aid)
                    journal.decide(previous, retry_disposition='not_needed')
                    journal.flush()
                    return value, '', aid
            category = result.get('category', '')
            if journal.decisions.get(aid, {}).get('invalidated'):
                purpose = 'cache_repair'
            elif category == 'deadline':
                reason = '135_minute_no_new_fit'
            elif category == 'nonconvergence':
                purpose = 'retry'
            elif category == 'cache_error' and row['fit_completed'] and row['phase'] in ('E_serialized_replay', 'model_save',
                                                                                          'feature_readback', 'feature_save',
                                                                                          'save_recovery_without_fit'):
                purpose = 'cache_repair'
            elif category in ('timeout', 'worker_exit', 'interrupted', 'fit_error', 'job_error') and not row['fit_completed']:
                purpose = 'retry'
            else:
                reason = 'failed_other_validity_or_persistence_check:' + (category or 'unclassified')
            if purpose == 'cache_repair' and previous['purpose'] == 'cache_repair' and not result['value']:
                reason = 'cache_repair_for_this_failure_already_used'
            if purpose == 'retry' and previous['purpose'] == 'retry':
                reason = 'one_failure_retry_already_used'
        if not reason:
            reason = journal.allowance(plan['kind'], purpose, previous, ctx['fit_cutoff'])
        if reason:
            if previous:
                journal.decide(previous, retry_disposition=reason)
                journal.flush()
            return None, reason, previous['attempt_id'] if previous else ''
        base = dict(plan)
        if previous and base['method'] in ('LR', 'SVM'):
            if journal.rows[previous['attempt_id']]['convergence_status'] in ('warning', 'iteration_limit') and purpose == 'retry':
                base['max_iter'] = 5000 if base['method'] == 'LR' else 20000
            else:
                base['max_iter'] = previous['max_iter']
        job, reason = journal.dispatch(base, purpose, previous, worker, ctx['fit_cutoff'])
        if reason:
            if previous:
                journal.decide(previous, retry_disposition=reason)
                journal.flush()
            return None, reason, previous['attempt_id'] if previous else ''
        history.append(job)


def available_name(seed, size, method, param):
    return f's{seed}-n{size}-{method}-p' + format(param, 'g').replace('.', 'p')


def missing_candidate(plan, reason, attempt):
    row = {k: '' for k in CANDIDATE_FIELDS}
    row.update({k: plan[k] for k in ('run_id', 'seed', 'size', 'method', 'param', 'priority', 'feature_id')})
    row.update(model_id=plan['run_id'], attempt_id=attempt, valid=0, reason=reason, replay_status='unavailable')
    return row


def combine_csv(target, fields, chunks):
    """Read verified attempt shards into one atomic table, retaining the original float64 spellings."""
    temp = None
    try:
        target = OUT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, mode='w', encoding='utf-8', newline='',
                                         prefix=target.name + '.', suffix='.tmp', delete=False) as out:
            temp = Path(out.name)
            writer = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            counts = Counter()
            for rel, digest, root, expected, segment in chunks:
                path = artifact(rel, root) if segment else checked_file(rel, digest, root)
                with path.open(newline='', encoding='utf-8-sig') as stream:
                    reader = csv.DictReader(stream)
                    require(reader.fieldnames == fields, 'Saved shard schema changed: ' + rel)
                    selected = (r for r in reader if r['feature_id'] == segment['feature_id'] and
                                r['split'] in segment['splits']) if segment else reader
                    count = 0
                    for row, key in zip(selected, expected, strict=True):
                        id_field = 'run_id' if 'run_id' in fields else 'feature_id'
                        actual = (row[id_field], row['split']) + ((row['sample_id'],) if 'sample_id' in fields else ())
                        require(actual == key, 'Saved shard differs from locked split and identity: ' + rel)
                        counts[row['split']] += 1
                        count += 1
                        writer.writerow(row)
                    require(count > 0, 'Empty adopted shard: ' + rel)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, target)
        return dict(counts)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def development_readback(features, candidates, journal, state, ctx):
    pred_chunks, sample_chunks, summary_chunks, replays = [], [], [], []
    feature_ids = {r['feature_id'] for r in features}
    for feature in features:
        m = validate_value(feature, 'feature', ctx)
        fid = feature['feature_id']
        ids = ctx['subsets'][(feature['seed'], feature['size'])]
        keys = [(fid, 'train', s) for s in ids] + [(fid, 'E', s) for s in ctx['e_ids']]
        for which, chunks, expected in [('samples', sample_chunks, keys), ('summary', summary_chunks, [(fid, 'train'), (fid, 'E')])]:
            files = m['coverage'][which]
            source, digest, root, segment = coverage_source(files, COVERAGE_FIELDS if which == 'samples' else SUMMARY_FIELDS)
            chunks.append((source, digest, root, expected, segment))
    valid = [r for r in candidates if r['valid'] == 1]
    for row in valid:
        m = validate_value(row, 'classifier')
        rid = row['run_id']
        require(row['feature_id'] in feature_ids and journal.rows[row['attempt_id']]['adopted_attempt_id'] == row['attempt_id'],
                'Candidate does not point to adopted feature and classifier')
        ids = ctx['subsets'][(row['seed'], row['size'])]
        keys = [(rid, 'train', s) for s in ids] + [(rid, 'E', s) for s in ctx['e_ids']]
        pred_chunks.append((m['predictions_path'], m['predictions_sha256'], 'models', keys, None))
        proof = {**m['replay'], 'run_id': rid, 'attempt_id': row['attempt_id'], 'feature_id': row['feature_id']}
        replays.append({k: proof[k] for k in REPLAY_FIELDS})
    counts = combine_csv('development-predictions.csv', PREDICTION_FIELDS, pred_chunks)
    coverage_counts = combine_csv('features/coverage-samples.csv', COVERAGE_FIELDS, sample_chunks)
    splits = combine_csv('features/coverage-summary.csv', SUMMARY_FIELDS, summary_chunks)
    write_csv('development-replay.csv', replays, REPLAY_FIELDS)
    actual = journal.budgets()
    require(actual['classifier']['dispatched'] <= 87 and actual['classifier']['retry'] <= 3 and
            actual['classifier']['cache_repair'] <= 3 and actual['feature']['dispatched'] <= 12 and
            actual['feature']['retry'] + actual['feature']['cache_repair'] <= 3, 'Charged budget exceeded')
    covered = len(features) == 9 and len(valid) == len(candidates) == 81 and counts == {'train': 79920, 'E': 48600}
    return_complete = (covered and coverage_counts == {'train': 8880, 'E': 5400} and splits == {'train': 9, 'E': 9} and
                       len(replays) == 81 and actual['feature']['initial'] == 9 and actual['classifier']['initial'] == 81)
    paths = ['attempts.csv', 'candidates.csv', 'features/index.csv', 'development-predictions.csv',
             'development-replay.csv', 'features/coverage-samples.csv', 'features/coverage-summary.csv']
    retire_coverage(features)
    readback = dict(status='passed' if return_complete else 'incomplete', checked_utc=utc(), input_sha256=state['input_sha256'],
                    development_input_sha256=sha_file('development-inputs.json'), output_sha256={p: sha_file(p) for p in paths},
                    budgets=actual, hard_job_timeout_seconds=120, baseline_fit_count=0, adaptation_extra_fit_count=0,
                    feature_count=len(features), planned_candidate_count=81, valid_candidates=len(valid),
                    invalid_candidates=[{'run_id': r['run_id'], 'reason': r['reason']} for r in candidates if not r['valid']],
                    prediction_counts=counts, coverage_sample_counts=coverage_counts, coverage_summary_counts=splits,
                    replay={'status': 'passed' if len(replays) == 81 else 'incomplete', 'passed': len(replays), 'planned': 81,
                            'abs_tol': 1e-12, 'rel_tol': 1e-12, 'path': 'development-replay.csv'},
                    maximum_job_seconds=max((r['elapsed_seconds'] for r in journal.rows.values()), default=0),
                    coverage_storage='Canonical tables only. Feature metadata authenticates each train/E segment by its original CSV digest.',
                    r_state='sealed')
    write_json('development-readback.json', readback)
    require(read_json('development-readback.json') == readback, 'Development readback differs after writing')
    return readback


def checkpoint(ctx, journal):
    path = OUT / 'development-90-minute-inventory.json'
    if time.time() >= ctx['start_epoch'] + 90 * 60 and not path.exists():
        write_json(path, dict(checked_utc=utc(), elapsed_minutes=(time.time() - ctx['start_epoch']) / 60,
                              budgets=journal.budgets(), completed_dispatches=len(journal.results), r_state='sealed'))


def main():
    require(not (OUT / 'selection-lock.json').exists() and not (OUT / 'evaluation-log.json').exists(),
            'Development is closed after the selection lock or evaluation opening')
    with controller_lock():
        protocol, state = freeze_inputs()
        readback = OUT / 'development-readback.json'
        if readback.exists() and read_json(readback)['status'] == 'passed':
            previous = read_json(readback)
            if all((OUT / path).is_file() and sha_file(path) == sha for path, sha in previous['output_sha256'].items()):
                for row in read_csv('candidates.csv'):
                    validate_value(row, 'classifier')
                for feature in read_csv('features/index.csv'):
                    validate_value(feature, 'feature')
                print('Existing complete T/E snapshot and output hashes verified. No new jobs dispatched.', flush=True)
                return 0
        ctx = load_context(protocol)
        journal = Journal(sha_json(state))
        worker = SerialWorker(ctx)
        features, candidates = [], []
        try:
            for seed in SEEDS:
                for size in QUOTAS:
                    checkpoint(ctx, journal)
                    plan = dict(run_id=f's{seed}-n{size}-TFIDF', kind='feature', seed=seed, size=size, method='TFIDF',
                                param='', priority='', feature_id='', max_iter=None)
                    feature, unavailable, _ = obtain(plan, journal, worker, ctx)
                    if feature:
                        features.append(feature)
                    write_csv('features/index.csv', features, FEATURE_FIELDS)
                    for method, params in ORDER.items():
                        for priority, param in enumerate(params, 1):
                            checkpoint(ctx, journal)
                            item = dict(run_id=available_name(seed, size, method, param), kind='classifier', seed=seed, size=size,
                                        method=method, param=param, priority=priority, feature_id=feature['feature_id'] if feature else '',
                                        max_iter={'NB': None, 'LR': 1000, 'SVM': 5000}[method], feature=feature)
                            if feature:
                                result, reason, attempt = obtain(item, journal, worker, ctx)
                            else:
                                result, reason, attempt = None, 'feature_unavailable:' + unavailable, ''
                            candidates.append(result or missing_candidate(item, reason, attempt))
                            write_csv('candidates.csv', candidates, CANDIDATE_FIELDS)
                    print(f'T/E seed={seed} size={size}: {sum(r["valid"] for r in candidates[-9:])}/9 valid, '
                          f'{len(journal.jobs)} charged jobs.', flush=True)
        finally:
            worker.stop()
            journal.flush()
        result = development_readback(features, candidates, journal, state, ctx)
        print('T/E development ' + result['status'] + '. ' + str(result['prediction_counts']), flush=True)
        return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    mp.freeze_support()
    sys.exit(main())
