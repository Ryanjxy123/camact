from __future__ import annotations
import contextlib
import csv
from datetime import datetime
import fcntl
import json
import os
import time
from pathlib import Path
import uuid
from .common import COMMIT, ROOT, bootstrap, fingerprint, now, read, safe_id, sha, verify_source, write
from .config import compatibility


def source_input(user_id, benchmark_root=None):
    """Strict allowlist: raw photos, profile and metadata only; no Task/GT reads."""
    from benchmark.paths import dataset_root
    root = dataset_root(benchmark_root) / 'users' / safe_id(user_id) / 'base_memory'
    root = root.resolve(strict=True)
    with (root / 'metadata.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    seen, ordered, hashes = set(), [], {}
    for row in rows:
        name = row['image']
        if Path(name).name != name or name in seen:
            raise ValueError('Duplicate/invalid canonical image ID: ' + name)
        seen.add(name)
        p = (root / 'images' / name).resolve(strict=True)
        if p.parent != root / 'images' or p.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            raise ValueError('Image outside the authorized user album or unsupported format')
        stamp = datetime.fromisoformat(row['datetaken'])
        hashes['images/' + name] = sha(p)
        ordered.append((stamp, name))
    actual = {p.name for p in (root / 'images').iterdir() if p.is_file()}
    if actual != seen or not seen:
        raise ValueError('metadata.csv and complete original album differ')
    for name in ('metadata.csv', 'profile.jpg'):
        p = (root / name).resolve(strict=True)
        if p.parent != root:
            raise ValueError('Profile/metadata escapes user source')
        hashes[name] = sha(p)
    ordered.sort()
    conversation = {'root_folder': str(root), 'profile_image': 'profile.jpg',
                    'turns': [{'date': stamp.date().isoformat(), 'user': {'image': 'images/' + name},
                               'image_path': str(root / 'images' / name)}
                              for stamp, name in ordered]}
    return conversation, {'user_id': user_id, 'source_dataset': str(root), 'files': hashes,
                          'image_count': len(ordered), 'input_hash': fingerprint(hashes)}


def validate(directory, *, expected_dimension=None, partial_images=None):
    bootstrap()
    from camroll_agent import store
    import numpy as np
    d = Path(directory)
    conv, source = read(d / 'conversation.json'), read(d / 'source_manifest.json')
    expected = [str((Path(conv['root_folder']) / t['user']['image']).resolve()) for t in conv['turns']]
    if partial_images is not None:
        if type(partial_images) is not int or not 0 < partial_images < len(expected):
            raise ValueError('Pilot must be a nonempty strict prefix of the original album')
        expected = expected[:partial_images]
    images, events, ops = (read(d / n) for n in ('images.json', 'events.json', 'operations.json'))
    errors = []
    if [i['path'] for i in images] != expected:
        errors.append('input_processed_order_or_count_mismatch')
    skipped = sum(str(i.get('caption', '')).startswith('[skipped:') for i in images)
    empty = sum(not str(i.get('caption', '')).strip() for i in images)
    if skipped or empty:
        errors.append('skipped_or_empty_captions')
    if len(ops) != len(images) or any(o.get('path') != i['path'] for o, i in zip(ops, images)):
        errors.append('operations_mismatch')
    names = [e['event'] for e in events]
    duplicate_names = len(names) - len(set(names))
    by_name = {e['event']: e for e in events}
    by_path = {i['path']: i for i in images}
    from .replay import replay, checkpoint_errors, relation_acceptance
    evidence = replay(d)
    errors.extend(evidence['errors'])
    relation = relation_acceptance(images, events, evidence)
    errors.extend(relation.pop('errors'))
    errors.extend(checkpoint_errors(d))
    # Source/configuration guards remain independent of rename provenance.
    current_conv, current_source = source_input(source['user_id'], Path(source['source_dataset']).parents[2])
    if source != current_source or conv != current_conv:
        errors.append('source_manifest_or_conversation_mismatch')
    if read(d / 'build_config.json') != read(d / 'build_manifest.json')['compatibility']:
        errors.append('build_configuration_mismatch')
    proven_aliases = ({row['alias_path']: row for row in evidence.get('path_aliases', [])}
                      if evidence['matches'] else {})
    for e in events:
        if any(p not in expected and p not in proven_aliases for p in e['images']):
            errors.append('event_contains_noninput_image_path')
    mapping = {}
    for p in expected:
        path = Path(p)
        rel = 'images/' + path.name
        if path.parent != Path(source['source_dataset']) / 'images' or not path.is_file() or sha(path) != source['files'].get(rel):
            errors.append('original_image_path_or_hash_mismatch')
        iid = store.image_id_for(p)
        if iid in mapping:
            errors.append('official_image_id_collision')
        mapping[iid] = {'user_id': source['user_id'], 'original_path': p,
                        'canonical_id': path.name, 'sha256': source['files'].get(rel)}
    counts = {}
    dimension = None
    index_evidence = {'matches': False, 'errors': ['missing_sqlite']}
    if (d / 'metadata.sqlite').is_file():
        from .index_acceptance import compare
        index_evidence = compare(d)
        errors.extend(index_evidence['errors'])
        conn = store.connect(d, read_only=True)
        try:
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                errors.append('sqlite_integrity')
            if conn.execute('PRAGMA foreign_key_check').fetchall():
                errors.append('sqlite_foreign_keys')
            for table in ('images', 'events', 'images_fts', 'events_fts'):
                counts[table] = conn.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0]
            if counts['images'] != len(expected) or counts['images_fts'] != len(expected) or counts['events'] != len(set(names)) or counts['events_fts'] != len(set(names)):
                errors.append('sqlite_counts_mismatch')
            event_ids = {r['name']: r['event_id'] for r in conn.execute('SELECT name,event_id FROM events')}
            for row in conn.execute('SELECT image_id,path,caption,event_id FROM images'):
                if row['image_id'] not in mapping or mapping[row['image_id']]['original_path'] != row['path']:
                    errors.append('sqlite_mapping_mismatch')
                original = by_path.get(row['path'], {})
                if row['caption'] != original.get('caption', '') or row['event_id'] != event_ids.get(original.get('event')):
                    errors.append('sqlite_caption_or_event_mismatch')
        finally:
            conn.close()
    else:
        errors.append('missing_sqlite')
    if duplicate_names:
        if evidence['matches'] and index_evidence['matches']:
            relation['warnings'].append('official_index_duplicate_event_name_collapse')
        else:
            errors.append('duplicate_event_names_collapsed_by_official_index')
    if (d / 'vector_store/manifest.json').is_file():
        v = read(d / 'vector_store/manifest.json')
        if v['embedding_model'] != read(d / 'build_config.json')['embedding']['model']:
            errors.append('embedding_model_mismatch')
        records = read(d / 'vector_store/records.json')
        from camroll_agent.vector import _load_records_from_outputs
        from dataclasses import asdict
        if records != [asdict(r) for r in _load_records_from_outputs(d)]:
            errors.append('vector_record_content_mismatch')
        dimension = v['dimension']
        counts['vectors'] = v['record_count']
        if v['record_count'] != len(images) + len(events) or len(records) != v['record_count']:
            errors.append('vector_record_count_mismatch')
        if expected_dimension is not None and dimension != expected_dimension:
            errors.append('embedding_dimension_mismatch')
        if v['backend'] == 'numpy':
            vectors = np.load(d / 'vector_store/vectors.npy', allow_pickle=False)
            if vectors.shape != (v['record_count'], dimension) or not np.isfinite(vectors).all():
                errors.append('invalid_vectors')
        else:
            import faiss
            ix = faiss.read_index(str(d / 'vector_store/memory.index'))
            if ix.ntotal != v['record_count'] or ix.d != dimension:
                errors.append('invalid_faiss_index')
    else:
        errors.append('missing_vector_store')
    return {'complete': not errors, 'errors': sorted(set(errors)), **relation,
            'official_replay': evidence, 'official_index': index_evidence,
            'official_index_collapsed_event_rows': duplicate_names, 'input_images': len(expected),
            'processed_images': len(images), 'valid_captions': len(images) - skipped - empty,
            'skipped': skipped, 'empty': empty, 'events': len(events), 'counts': counts,
            'dimension': dimension, 'mapping': mapping}


def artifact_hashes(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(Path(directory).rglob('*'))
            if p.is_file() and p.name != 'build_manifest.json'}


def check(directory, config=None, user_id=None):
    verify_source()
    d = Path(directory).resolve(strict=True)
    m = read(d / 'build_manifest.json')
    if not m.get('complete') or m.get('mock') or m['camroll_commit'] != COMMIT:
        raise ValueError('Memory is not a completed, real, pinned build')
    if user_id and m['user_id'] != user_id:
        raise ValueError('Cross-user memory access denied')
    if config and m['compatibility'] != compatibility(config):
        raise ValueError('Incompatible VLM/Embedding configuration; explicitly build a new version')
    if m['artifacts'] != artifact_hashes(d):
        raise ValueError('Frozen memory artifact hash mismatch')
    v = validate(d, expected_dimension=m['compatibility']['embedding']['dimension'])
    if not v['complete'] or read(d / 'image_mapping.json') != v['mapping']:
        raise ValueError('Memory integrity failed: ' + ', '.join(v['errors']))
    _, source = source_input(m['user_id'], config['formal'].get('benchmark_root') if config else None)
    if source != read(d / 'source_manifest.json'):
        raise ValueError('Source data changed; explicitly build a new memory version')
    return m


def check_manifest_binding(directory, config, user_id, expected_sha256):
    """Trust a full check performed by the scheduler, pinned to its immutable manifest hash."""
    verify_source()
    d = Path(directory).resolve(strict=True)
    path = d / 'build_manifest.json'
    if sha(path) != expected_sha256:
        raise ValueError('Frozen memory manifest changed after scheduler validation')
    m = read(path)
    if (not m.get('complete') or m.get('mock') or m.get('camroll_commit') != COMMIT
            or m.get('user_id') != user_id or not isinstance(m.get('artifacts'), dict)):
        raise ValueError('Memory manifest is not a matching completed frozen build')
    if m.get('compatibility') != compatibility(config):
        raise ValueError('Incompatible VLM/Embedding configuration; explicitly build a new version')
    return m


def freeze_existing(config, directory):
    """Accept and freeze retained official outputs without model requests."""
    verify_source()
    d = Path(directory).resolve(strict=True)
    root = Path(config['memory_root']).resolve(strict=True)
    if root not in d.parents:
        raise ValueError('Memory directory must be inside the configured memory root')
    with (d.parent / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _freeze_existing_locked(config, d)


def _freeze_existing_locked(config, d):
    started = time.monotonic()
    manifest = read(d / 'build_manifest.json')
    if manifest.get('complete') or manifest.get('mock') or manifest.get('camroll_commit') != COMMIT:
        raise ValueError('Only incomplete real builds from the pinned CamRoll commit can be frozen')
    if manifest.get('compatibility') != compatibility(config):
        raise ValueError('Incompatible VLM/Embedding configuration')
    source_manifest = read(d / 'source_manifest.json')
    conversation, current_source = source_input(
        source_manifest['user_id'], config['formal'].get('benchmark_root'))
    if source_manifest != current_source or read(d / 'conversation.json') != conversation:
        raise ValueError('Source data changed; retained memory cannot be frozen')

    validation = validate(d, expected_dimension=config['roles']['embedding']['dimension'])
    if not validation['complete']:
        raise ValueError('Official output failed integrity: ' + ', '.join(validation['errors']))
    mapping = validation.pop('mapping')
    write(d / 'image_mapping.json', mapping)
    write(d / 'validation.json', validation)
    manifest.update(validation, complete=True, finished_at=now(), accepted_existing_outputs=True,
                    source_dataset=current_source['source_dataset'], input_hash=current_source['input_hash'],
                    input_files=current_source['files'], build_id=d.name,
                    artifacts=artifact_hashes(d))
    from .clients import summarize
    ledger = d / 'requests.jsonl'
    manifest['model_usage'] = summarize([ledger]) if ledger.is_file() else {}
    manifest['acceptance_seconds'] = time.monotonic() - started
    write(d / 'build_manifest.json', manifest)
    for path in d.rglob('*'):
        path.chmod(0o555 if path.is_dir() else 0o444)
    d.chmod(0o555)
    return d


def select(config, user_id):
    parent = Path(config['memory_root']) / safe_id(user_id)
    candidates = sorted(parent.glob('*/build_manifest.json'), key=lambda p: p.parent.name, reverse=True)
    for path in candidates:
        manifest = read(path)
        if manifest.get('complete') and not manifest.get('mock') and manifest.get('compatibility') == compatibility(config):
            check(path.parent, config, user_id)
            return path.parent
    raise ValueError('No compatible frozen memory for ' + user_id + '; run memory-build')


def build(config, user_id, *, rebuild=False, resume=False, vlm=None, embedding=None, mock=False):
    started = time.monotonic()
    bootstrap()
    verify_source()
    from camroll_agent import build_memory, index
    from .checkpoints import recover, save, CheckpointVLM
    from .clients import make_clients
    from .config import require_credentials
    conversation, source = source_input(user_id, config['formal'].get('benchmark_root'))
    key = fingerprint({'source': source, 'compatibility': compatibility(config), 'commit': COMMIT, 'mock': mock})[:20]
    parent = Path(config['memory_root']) / safe_id(user_id)
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matches = sorted(parent.glob(key + '-*'), reverse=True)
        if not rebuild:
            for d in matches:
                m = read(d / 'build_manifest.json')
                if m.get('complete'):
                    if not mock:
                        check(d, config, user_id)
                    return d
        pending = [d for d in matches if not read(d / 'build_manifest.json').get('complete')]
        if pending and not (resume or rebuild):
            raise ValueError('Incomplete build exists; use --resume or --rebuild')
        if resume and pending and not rebuild:
            d = pending[0]
        else:
            d = parent / (key + '-' + datetime.now().strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8])
            d.mkdir()
            write(d / 'conversation.json', conversation)
            write(d / 'source_manifest.json', source)
            write(d / 'build_config.json', compatibility(config))
            write(d / 'build_manifest.json', {'complete': False, 'user_id': user_id, 'started_at': now(),
                  'camroll_commit': COMMIT, 'compatibility': compatibility(config), 'mock': mock})
        if read(d / 'source_manifest.json') != source or read(d / 'conversation.json') != conversation:
            raise ValueError('Resume input differs')
        if vlm is None or embedding is None:
            require_credentials(config, ('memory_vlm', 'embedding'))
            vlm, embedding = make_clients(config, d / 'requests.jsonl', phase='offline', user_id=user_id,
                                           task_id=None, session_id=d.name, experiment_id=d.name)
        manifest = read(d / 'build_manifest.json')
        try:
            recover(d)
            with (d / 'build.log').open('a') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                # Original checkpoint/resume semantics, with per-image checkpoints to reduce replay.
                have_checkpoint = all((d / n).is_file() for n in ('images.json', 'events.json', 'operations.json'))
                build_memory.run(d / 'conversation.json', d, vlm=CheckpointVLM(vlm, d), resume=have_checkpoint,
                                 checkpoint_every=1)
                save(d)
                index.run(d, embedding_model=config['roles']['embedding']['model'], embedding_client=embedding)
            validation = validate(d, expected_dimension=config['roles']['embedding']['dimension'])
            write(d / 'image_mapping.json', validation.pop('mapping'))
            write(d / 'validation.json', validation)
            manifest.update(validation, finished_at=now(), source_dataset=source['source_dataset'],
                            input_hash=source['input_hash'], input_files=source['files'], build_id=d.name,
                            latest_attempt_seconds=time.monotonic() - started, artifacts=artifact_hashes(d))
            from .clients import summarize
            manifest['model_usage'] = summarize([d / 'requests.jsonl'])
            write(d / 'build_manifest.json', manifest)
            if not validation['complete']:
                raise ValueError('Official output failed integrity: ' + ', '.join(validation['errors']))
            for p in d.rglob('*'):
                p.chmod(0o555 if p.is_dir() else 0o444)
            d.chmod(0o555)
            return d
        except BaseException as exc:
            if not read(d / 'build_manifest.json').get('complete'):
                manifest.update(complete=False, failure_type=type(exc).__name__, interrupted_at=now())
                write(d / 'build_manifest.json', manifest)
            raise
