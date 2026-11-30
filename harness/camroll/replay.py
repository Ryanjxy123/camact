"""Read-only acceptance evidence from the pinned CamRoll implementation."""
from dataclasses import asdict
from pathlib import Path
import shutil
import os

from .common import COMMIT, bootstrap, fingerprint, read, sha, verify_source


def replay(directory):
    """Reparse retained responses and replay official steps without API or writes.

    A saved operation is evidence only when its raw response, parsed output,
    ImageRow, StepRecord and final EventRows all agree with the official code.
    Rename provenance is kept by event position, never inferred from names.
    """
    bootstrap()
    verify_source()
    from camroll_agent import build_memory as official

    d = Path(directory)
    result = {'camroll_commit': COMMIT, 'matches': False, 'replayed_steps': 0,
              'errors': [], 'update_renames': [], 'proven_history': [],
              'path_aliases': [], 'resume_noop_normalizations': []}
    try:
        conv = official._load_conversation(d / 'conversation.json')
        images, events, operations = (read(d / n) for n in
                                      ('images.json', 'events.json', 'operations.json'))
        if not all(isinstance(rows, list) for rows in (images, events, operations)):
            raise ValueError('invalid_row_collections')
        if len(operations) != len(images) or not images:
            raise ValueError('operation_count_mismatch')
        if [i['path'] for i in images] != [str(p) for p in conv['image_paths'][:len(images)]]:
            raise ValueError('noncanonical_image_prefix')
        if len(images) > len(conv['image_paths']):
            raise ValueError('noncanonical_image_prefix')

        source = read(d / 'source_manifest.json')
        user_id = source['user_id']
        input_by_name = {Path(path).name: str(path) for path in conv['image_paths']}
        if len(input_by_name) != len(conv['image_paths']):
            raise ValueError('nonunique_input_image_names')

        event_rows, image_rows, operation_rows, assigned = [], [], [], []
        for number, (image, operation) in enumerate(zip(images, operations), 1):
            path = conv['image_paths'][number - 1]
            date = conv['date_lookup'][str(path)]

            class RetainedResponse:
                def generate(self, prompt, image_paths):
                    return operation['raw_response']

            # _run_step performs the original JSON parsing and normalization.
            decision = official._run_step(
                vlm=RetainedResponse(), profile_path=str(conv['profile_image_path']),
                current_image=path, current_date=date, lookback_k=conv['lookback_k'],
                library_description=conv['library_description'], image_rows=image_rows,
                event_rows=event_rows, extras=conv['extra_lookup'].get(str(path)))
            payload = decision.get('event') or {}
            for raw_path in payload.get('images', []):
                candidate = input_by_name.get(Path(str(raw_path)).name)
                suffix = f'/benchmark/users/{user_id}/base_memory/images/{Path(str(raw_path)).name}'
                if (candidate and str(raw_path).endswith(suffix)
                        and str(raw_path) != candidate):
                    result['path_aliases'].append({
                        'alias_path': str(raw_path), 'canonical_path': candidate,
                        'image_name': Path(candidate).name,
                        'source_sha256': source['files'].get('images/' + Path(candidate).name),
                        'step': number,
                    })
            previous_name = event_rows[-1].event if event_rows else None
            previous_count = len(event_rows)
            event_name = official._apply_event_operation(
                decision=decision, event_rows=event_rows, current_image=path,
                date_lookup=conv['date_lookup'])
            slot = len(event_rows) - 1 if event_name else None
            if (decision['operation'] == 'UPDATE' and previous_count
                    and previous_name != event_name):
                result['update_renames'].append(
                    {'step': number, 'event_position': slot,
                     'before': previous_name, 'after': event_name})
            row = official.ImageRow(
                image=path.name, caption=decision['image_caption'], path=str(path),
                date=date, operation=decision['operation'], event=event_name,
                location=decision.get('location', ''), people=decision.get('people', []))
            # A prefix pilot uses its selected total; resumed steps use full total.
            total = operation['total']
            if type(total) is not int or not number <= total <= len(conv['image_paths']):
                raise ValueError('invalid_operation_total')
            record = official.StepRecord(
                step=number, total=total, image=row.image, path=row.path, date=row.date,
                operation=row.operation, event=row.event,
                parsed_output=decision['parsed_output'], raw_response=decision['raw_response'])
            # The pinned resume loader stringifies JSON null in ImageRow.event.
            if (image.get('event') == 'None' and operation.get('event') == 'None'
                    and decision['operation'] == 'NO_OP' and decision.get('event') is None
                    and row.event is None):
                row.event = record.event = 'None'
                result['resume_noop_normalizations'].append(
                    {'path': row.path, 'step': number,
                     'source': 'pinned _load_existing JSON-null string conversion'})
            image_rows.append(row)
            operation_rows.append(record)
            assigned.append(slot)
            if asdict(row) != image:
                result['errors'].append('official_replay_image_mismatch')
            if asdict(record) != operation:
                result['errors'].append('official_replay_operation_mismatch')
            result['replayed_steps'] = number
        if [asdict(e) for e in event_rows] != events:
            result['errors'].append('official_replay_event_mismatch')

        for number, (image, slot) in enumerate(zip(image_rows, assigned), 1):
            if slot is None:
                continue
            final = event_rows[slot]
            changes = [r['step'] for r in result['update_renames']
                       if r['event_position'] == slot and r['step'] > number]
            if image.event != final.event and changes and image.path in final.images:
                result['proven_history'].append(
                    {'path': image.path, 'historical_name': image.event,
                     'final_name': final.event, 'event_position': slot,
                     'image_step': number, 'subsequent_update_steps': changes})
        result['path_aliases'] = sorted(
            {row['alias_path']: row for row in result['path_aliases']}.values(),
            key=lambda row: row['alias_path'])
        result['errors'] = sorted(set(result['errors']))
        result['matches'] = not result['errors']
        result['artifact_sha256'] = {n: sha(d / n) for n in
                                     ('events.json', 'images.json', 'operations.json')}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        # Malformed/incomplete evidence never grants compatibility.
        result['errors'].append('official_replay_invalid_evidence')
        result['errors'] = sorted(set(result['errors']))
    return result


def checkpoint_errors(directory):
    """Inspect checkpoint consistency; never recover or rewrite saved artifacts."""
    d = Path(directory)
    if not (d / 'resume_checkpoint.json').exists():
        return ['missing_resume_checkpoint']
    try:
        from .checkpoints import FILES, coherent
        checkpoint = read(d / 'resume_checkpoint.json')
        files = checkpoint['files']
        if (checkpoint['sha256'] != fingerprint(files)
                or set(files) != set(FILES) or not coherent(d)
                or any((d / name).read_text() != text for name, text in files.items())):
            return ['checkpoint_artifact_mismatch']
    except (OSError, ValueError, KeyError, TypeError):
        return ['checkpoint_artifact_mismatch']
    return []


def relations(images, events):
    """The original strict relation checks, with per-edge evidence."""
    # Names are not event identities: retain every original edge even when
    # two official EventRows share a name. Final index checks remain separate.
    edges = {(e['event'], path) for e in events for path in e['images']}
    by_path = {i['path']: i for i in images}
    mismatches = []
    for image in images:
        name = image.get('event')
        if name and (name, image['path']) not in edges:
            mismatches.append({'path': image['path'], 'image_event': name,
                               'event_position': None})
    for slot, event in enumerate(events):
        for path in event['images']:
            if by_path.get(path, {}).get('event') != event['event']:
                mismatches.append({'path': path, 'image_event': by_path.get(path, {}).get('event'),
                                   'event_position': slot})
    return mismatches


def relation_acceptance(images, events, evidence):
    mismatches = relations(images, events)
    proven = {p['path']: p for p in evidence['proven_history']} if evidence['matches'] else {}
    history_mismatches = [m for m in mismatches if (
        m['path'] in proven and m['image_event'] == proven[m['path']]['historical_name']
        and m['event_position'] in (None, proven[m['path']]['event_position']))]
    resume_noops = ({row['path'] for row in evidence.get('resume_noop_normalizations', [])}
                    if evidence['matches'] else set())
    resume_mismatches = [m for m in mismatches if (
        m['path'] in resume_noops and m['image_event'] == 'None'
        and m['event_position'] is None)]
    accepted = history_mismatches + resume_mismatches
    unexplained = [m for m in mismatches if m not in accepted]
    historical = {m['path'] for m in history_mismatches}
    names = {e['event'] for e in events}
    unmatched = sum(bool(i.get('event')) and i['event'] not in names for i in images)
    path_aliases = {row['alias_path']: row for row in evidence.get('path_aliases', [])}
    by_path = by_path_for(images)
    alias_mismatches = []
    for mismatch in unexplained:
        alias = path_aliases.get(mismatch['path'])
        image = by_path.get(alias['canonical_path']) if alias else None
        event_matches = (mismatch['event_position'] is not None
                         and mismatch['event_position'] < len(events)
                         and image is not None
                         and events[mismatch['event_position']]['event'] == image.get('event'))
        if image and event_matches:
            alias_mismatches.append(mismatch)
    unexplained = [m for m in unexplained if m not in alias_mismatches]
    warnings = []
    if historical:
        warnings.append('official_update_historical_event_name')
    if resume_mismatches:
        warnings.append('official_resume_noop_event_null_stringification')
    if alias_mismatches:
        warnings.append('official_output_historical_path_alias')
    return {'errors': ['image_event_relation_mismatch'] if unexplained else [],
            'warnings': warnings,
            'official_output_historical_path_aliases': [
                path_aliases[m['path']] for m in alias_mismatches],
            'official_resume_noop_normalization_count': len(resume_mismatches),
            'official_update_rename_count': len(evidence['update_renames']),
            'historical_event_name_mismatch_images': len(historical),
            'historical_event_name_mismatch_ratio': len(historical) / len(images) if images else 0,
            'original_index_unmatched_event_images': unmatched,
            'original_index_unmatched_event_ratio': unmatched / len(images) if images else 0,
            'unexplained_relation_count': len(unexplained)}


def by_path_for(images):
    return {image['path']: image for image in images}
