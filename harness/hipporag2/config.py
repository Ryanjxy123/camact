"""Configure the published MM-RAG adapter and a frozen native index."""
from pathlib import Path

from benchmark.paths import project_path
from .common import read
from .frozen import index_config

HERE = Path(__file__).resolve().parent
METHOD = 'hipporag2-mm-rag'
FORBIDDEN = frozenset({'album_search', 'album_browse', 'album_get_metadata', 'image_view',
                       'search', 'grep', 'list_by_date', 'get', 'view_image'})


def frozen_index_config(config):
    return {**config, 'roles': {**config['roles'],
        'embedding': config['frozen_index_embedding']}}


def load(path, *, credentials=True, benchmark_root=None):
    from harness.camroll.config import load as base_load, require_credentials
    from harness.common.roles import require_deepseek_model

    selected = project_path(path)
    raw = read(selected)
    config = base_load(selected, benchmark_root=benchmark_root)
    config.update({k: v for k, v in raw.items() if k not in {'memory_root', 'camact_config'}})
    for key in ('index_root', 'archive'):
        config[key] = str(project_path(config[key]))
    config['tested_agent_model'] = raw.get('tested_agent_model') or config['roles']['agent']['model']
    config['roles']['agent']['model'] = config['tested_agent_model']
    config['roles']['openie'] = dict(raw['openie'])
    config['frozen_index_embedding'] = dict(config['roles']['embedding'])
    config['roles']['embedding'] = {**config['roles']['embedding'], **raw.get('online_embedding', {})}
    for role in config['roles'].values():
        require_deepseek_model(role['model'])
    if (config['roles']['embedding']['model'], config['roles']['embedding']['dimension']) != (
            config['frozen_index_embedding']['model'], config['frozen_index_embedding']['dimension']):
        raise ValueError('Query embeddings must use the same model and dimension as the frozen index')
    if credentials:
        require_credentials(config, ('agent', 'simulator', 'judge', 'openie', 'embedding'))
    return config
