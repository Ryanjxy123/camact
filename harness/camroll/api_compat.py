"""External image-input compatibility for dimension-limited VLM endpoints."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image


class DimensionSafeVLM:
    """Resize only oversized API image inputs; official memory paths stay intact."""

    def __init__(self, inner, directory, *, max_dimension=4096):
        if type(max_dimension) is not int or max_dimension < 1:
            raise ValueError('max_dimension must be a positive integer')
        self.inner = inner
        self.directory = Path(directory)
        self.max_dimension = max_dimension
        self.manifest = self.directory / 'api_input_derivatives.jsonl'

    def _adapt(self, path):
        path = Path(path)
        with Image.open(path) as image:
            width, height = image.size
            if max(width, height) <= self.max_dimension:
                return str(path)
            scale = self.max_dimension / max(width, height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resized = image.convert('RGB').resize(size, Image.Resampling.LANCZOS)
            output = self.directory / 'api_input_derivatives' / (hashlib.sha256(path.read_bytes()).hexdigest() + '.jpg')
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                buffer = io.BytesIO()
                resized.save(buffer, format='JPEG', quality=92, optimize=True)
                temporary = output.with_suffix('.jpg.tmp')
                temporary.write_bytes(buffer.getvalue())
                temporary.replace(output)
            record = {
                'source_path': str(path),
                'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'source_size': [width, height],
                'api_path': str(output),
                'api_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                'api_size': list(size),
                'max_dimension': self.max_dimension,
            }
            with self.manifest.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
            return str(output)

    def generate(self, prompt, image_paths):
        return self.inner.generate(prompt, [self._adapt(path) for path in image_paths])
