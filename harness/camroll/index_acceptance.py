"""Compare the saved SQLite/FTS store with the pinned official index projection.

Only a disposable audit copy is indexed. Production artifacts are read-only;
the one-dimensional audit embeddings never leave that copy or enter retrieval.
"""
from pathlib import Path
from contextlib import closing
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from .common import bootstrap, fingerprint, sha, verify_source


def _snapshot(directory):
    from camroll_agent import store
    conn = store.connect(directory, read_only=True)
    try:
        schema = [tuple(r) for r in conn.execute(
            'SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name')]
        tables = {}
        for name in ('events', 'images', 'events_fts', 'images_fts'):
            quoted = '"' + name.replace('"', '""') + '"'
            cursor = conn.execute('SELECT rowid,* FROM ' + quoted + ' ORDER BY rowid')
            tables[name] = {'columns': [c[0] for c in cursor.description],
                            'rows': [[{'blob_hex': v.hex()} if isinstance(v, bytes) else v
                                      for v in r] for r in cursor]}
        return {'schema': schema, 'tables': tables}
    finally:
        conn.close()


def compare(directory):
    """No API calls, production writes, repairs, or replacement index outputs."""
    bootstrap()
    verify_source()
    from camroll_agent import index
    d = Path(directory).resolve()
    result = {'matches': False, 'errors': [], 'new_api_requests': 0,
              'production_artifacts_modified': False,
              'method': 'pinned index.run on disposable copy; exact SQLite/FTS tables'}

    class AuditEmbedding:
        def embed_many(self, texts):
            return [[1.0] for _ in texts]

    try:
        before = {n: sha(d / n) for n in ('events.json', 'images.json', 'metadata.sqlite')}
        scratch = d.parents[2] / 'runs/index_acceptance'
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='official-index-', dir=scratch) as name:
            copy = Path(name)
            for n in ('events.json', 'images.json'):
                shutil.copyfile(d / n, copy / n)
            index.run(copy, embedding_model='audit-only-no-api', embedding_client=AuditEmbedding())
            expected, actual = _snapshot(copy), _snapshot(d)
            # Validate FTS postings in a copy: SQLite's FTS integrity command
            # uses INSERT syntax even though it only checks the index.
            shutil.copyfile(d / 'metadata.sqlite', copy / 'retained.sqlite')
            with closing(sqlite3.connect(copy / 'retained.sqlite')) as conn:
                for table in ('events_fts', 'images_fts'):
                    conn.execute('INSERT INTO ' + table + '(' + table +
                                 ") VALUES ('integrity-check')")
        result['expected_sha256'] = fingerprint(expected)
        result['actual_sha256'] = fingerprint(actual)
        result['matches'] = actual == expected
        result['differing_tables'] = sorted(
            n for n in set(expected['tables']) | set(actual['tables'])
            if actual['tables'].get(n) != expected['tables'].get(n))
        if not result['matches']:
            result['errors'].append('official_sqlite_index_mismatch')
        result['production_artifacts_modified'] = any(sha(d / n) != h for n, h in before.items())
        if result['production_artifacts_modified']:
            result['errors'].append('index_validation_artifact_changed')
            result['matches'] = False
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        result['errors'].append('official_sqlite_index_invalid')
    return result
