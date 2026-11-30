"""Bounded full-frame grids: parse retained recipes, replay only fixed argv."""
from __future__ import annotations

import ast
import copy
import io
from pathlib import Path
import re
import shlex
import tempfile

from PIL import Image, ImageChops, ImageStat

from evaluation.camact_eval import visual_ffmpeg_exact as ffmpeg
from evaluation.camact_eval.visual_native_exact import _checked_context, _content_identity, replay_source
from evaluation.camact_eval.visual_provenance import digest

_cache = {}


def recipe(command, destination):
    """Two complete, literal recipe shapes; never interpret arbitrary programs."""
    match = re.fullmatch(r"cd /tmp/coast && python3 - <<'PYEOF'\n(.*)\nPYEOF", command, re.S)
    if match:
        body = match[1]
        try:
            tree = ast.parse(body)
            indexes = ast.literal_eval(tree.body[1].value)
        except (ValueError, SyntaxError, AttributeError, IndexError):
            return None
        if (not isinstance(indexes, list) or not 2 <= len(indexes) <= 25
                or any(type(i) is not int or not 1 <= i <= 99 for i in indexes)
                or len(set(indexes)) != len(indexes)):
            return None
        shape = re.search(r'scale=(\d+):(\d+):force_original_aspect_ratio=decrease,pad=\1:\2:', body)
        layout = re.search(r"layout='([0-9_|]+)'", body)
        if not shape or not layout:
            return None
        width, height = map(int, shape.groups())
        expected = ("import subprocess\nidx=" + repr(indexes) + "\ninputs=[]\nfor i in idx:\n"
            "    inputs += ['-i', f'/tmp/coast/seq/{i:02d}.jpg']\n"
            "parts=[f'[{k}:v]scale=" + str(width) + ":" + str(height) + ":force_original_aspect_ratio=decrease,pad="
            + str(width) + ":" + str(height) + ":(ow-iw)/2:(oh-ih)/2[t{k}]' for k in range(len(idx))]\n"
            "layout='" + layout[1] + "'\n"
            "stack=''.join(f'[t{k}]' for k in range(len(idx)))+f'xstack=inputs={len(idx)}:layout={layout}:fill=black'\n"
            "fc=';'.join(parts)+';'+stack\n"
            "subprocess.run(['ffmpeg','-loglevel','error','-y']+inputs+['-filter_complex',fc,'-frames:v','1',"
            + repr(destination) + "],check=True,env={'LD_LIBRARY_PATH':'/usr/lib/x86_64-linux-gnu/atlas','PATH':'/usr/bin:/bin'})\n"
            "print('done')")
        if ast.dump(tree) != ast.dump(ast.parse(expected)):
            return None
        sources = ['/tmp/coast/seq/' + f'{i:02d}.jpg' for i in indexes]
        labels = ['t' + str(i) for i in range(len(indexes))]
        positions = [tuple(map(int, p.split('_'))) for p in layout[1].split('|')]
        fill, mapped = ':fill=black', False
    else:
        try:
            words = shlex.split(command.replace('\\\n', ' '))
        except ValueError:
            return None
        if (len(words) < 15 or not words[0].startswith('IMG=/')
                or words[1] != 'LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/atlas'
                or words[2:7] != ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y']
                or words[-4:] != ['&&', 'ls', '-lh', destination]):
            return None
        argv = words[7:-4]
        sources = []
        while len(argv) >= 2 and argv[0] == '-i':
            if not re.fullmatch(r'\$IMG/[0-9]+\.jpg', argv[1]):
                return None
            sources.append(words[0][4:] + argv[1][4:])
            argv = argv[2:]
        if len(argv) != 7 or argv[:1] != ['-filter_complex'] or argv[2:] != ['-map', '[out]', '-frames:v', '1', destination]:
            return None
        pieces = argv[1].split(';')
        if len(pieces) != len(sources) + 1 or not 2 <= len(sources) <= 25:
            return None
        parsed = [re.fullmatch(r'\[(\d+):v\]scale=(\d+):(\d+):force_original_aspect_ratio=decrease,pad=\2:\3:\(ow-iw\)/2:\(oh-ih\)/2\[a\1\]', p) for p in pieces[:-1]]
        if any(p is None for p in parsed):
            return None
        width, height = map(int, parsed[0].groups()[1:])
        if any(p.groups() != (str(i), str(width), str(height)) for i, p in enumerate(parsed)):
            return None
        labels = ['a' + str(i) for i in range(len(sources))]
        prefix = ''.join('[' + label + ']' for label in labels) + 'xstack=inputs=' + str(len(sources)) + ':layout='
        if not pieces[-1].startswith(prefix) or not pieces[-1].endswith('[out]'):
            return None
        layout = pieces[-1][len(prefix):-5]
        if not re.fullmatch(r'[0-9_|]+', layout):
            return None
        positions = [tuple(map(int, p.split('_'))) for p in layout.split('|')]
        fill, mapped = '', True
    if (not 16 <= width <= 1024 or not 16 <= height <= 1024 or len(positions) != len(sources)
            or len(set(positions)) != len(positions)
            or any(x % width or y % height or x + width > 4096 or y + height > 4096 for x, y in positions)):
        return None
    filt = ';'.join(f'[{i}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[{label}]'
        for i, label in enumerate(labels))
    filt += ';' + ''.join('[' + label + ']' for label in labels) + f'xstack=inputs={len(sources)}:layout='
    filt += '|'.join(f'{x}_{y}' for x, y in positions) + fill + ('[out]' if mapped else '')
    return dict(sources=sources, filter=filt, mapped=mapped, positions=positions, tile_size=[width, height])


def prove(data, context, requests, originals, required):
    if not _checked_context(context) or context.get('producer', {}).get('family') != 'codex':
        return None
    origins = [o for o in context.get('native_tool_results', []) if o.get('producer_success') is True
        and o.get('producer_sequence', 10**10) < context['request_sequence']
        and o.get('native_tool', {}).get('name') == 'view_image']
    paths = {o.get('native_tool', {}).get('input', {}).get('path') for o in origins}
    if len(paths) != 1:
        return None
    destination = next(iter(paths)); root = Path(context['capture_root'])
    canvas = ffmpeg._local_asset(root, destination)
    if canvas is None or canvas.stat().st_size > 20_000_000:
        return None
    matches = []
    for request, tool, command in ffmpeg._commands(requests, min(o['producer_sequence'] for o in origins)):
        parsed = recipe(command, destination)
        receipts = [r for r in request.get('_terminal_native_results', []) if r['native_tool_id'] == tool.get('id')]
        if parsed and len(receipts) == 1:
            matches.append((request, tool, command, parsed, receipts[0]))
    if len(matches) != 1:
        return None
    request, tool, command, parsed, receipt = matches[0]
    identities = {name: _content_identity(path) for name, path in originals.items()}
    sources, names = [], []
    for value in parsed['sources']:
        if not value.startswith('/tmp/') and value not in {str(Path(p).resolve()) for p in originals.values()}:
            return None
        source = ffmpeg._local_asset(root, value) if value.startswith('/tmp/') else Path(value)
        if source is None or source.is_symlink() or not source.is_file():
            return None
        content = _content_identity(source)[1]
        candidates = [name for name, identity in identities.items() if identity[1] == content]
        if len(candidates) != 1:
            return None
        name = candidates[0]
        if not value.startswith('/tmp/') and source.resolve() != Path(originals[name]).resolve():
            return None
        sources.append(Path(originals[name])); names.append(name)
    if len(set(names)) != len(names):
        return None
    key = (tuple(sorted(identities.items())), tuple(names), parsed['filter'], _content_identity(canvas),
        _content_identity(root / 'native-events.json'), _content_identity(ffmpeg.FFMPEG), digest(data), digest(command.encode()),
        tuple(sorted(required or originals)))
    if key not in _cache:
        def replay(inputs, directory):
            args = [part for source in inputs for part in ['-i', str(source)]]
            args += ['-filter_complex', parsed['filter']] + (['-map', '[out]'] if parsed['mapped'] else [])
            return ffmpeg._run(args, directory / 'canvas.jpg')
        with tempfile.TemporaryDirectory(prefix='camact-full-frame-grid-proof-') as temporary:
            directory = Path(temporary)
            encoded = replay(sources, directory)
            if encoded != canvas.read_bytes():
                return None
            with Image.open(canvas) as image:
                canvas_size = image.size
            with Image.open(io.BytesIO(data)) as image:
                size = list(image.size)
            codec = None if encoded == data else replay_source(canvas, size, digest(data), context)
            if encoded != data and not codec:
                return None
            selected = set(names) & set(required or originals)
            for name in tuple(selected):
                signature = ffmpeg._signature(originals[name])[1]
                for other in originals:
                    if other == name or max(ImageStat.Stat(ImageChops.difference(signature, ffmpeg._signature(originals[other])[1])).mean) > 12:
                        continue
                    alternate = list(sources)
                    alternate[names.index(name)] = Path(originals[other])
                    candidate = replay(alternate, directory)
                    if candidate == encoded or (candidate and codec and replay_source(directory / 'canvas.jpg', size, digest(data), context)):
                        selected.discard(name)
                        break
            if not selected:
                return None
        if any(_content_identity(originals[name]) != identity for name, identity in identities.items()) or _content_identity(canvas) != key[3]:
            return None
        width, height = parsed['tile_size']
        _cache[key] = dict(image_ids=sorted(selected), identity_route='verified_composite', transformation=dict(
            schema_version='camact.image_provenance.v1', verification='encoded_sha256_exact',
            engine='fixed_ffmpeg_4_4_2', ffmpeg_sha256=ffmpeg.FFMPEG_SHA, filter=parsed['filter'],
            retained_canvas_sha256=digest(encoded), payload_sha256=digest(data), native_codec=codec,
            recipe_request_id=request['id'], recipe_request_sha256=request['request_sha256'],
            recipe_response_sha256=request['response_sha256'], recipe_tool_id=tool['id'],
            command_sha256=digest(command.encode()), native_receipt=receipt,
            members=[dict(image_id=name, original_sha256=identities[name][1], visible_source_fraction=1.0,
                payload_rectangle=[round(parsed['positions'][i][0] * size[0] / canvas_size[0]),
                    round(parsed['positions'][i][1] * size[1] / canvas_size[1]),
                    round((parsed['positions'][i][0] + width) * size[0] / canvas_size[0]),
                    round((parsed['positions'][i][1] + height) * size[1] / canvas_size[1])])
                for i, name in enumerate(names) if name in selected]))
    result = copy.deepcopy(_cache[key]); result['transformation']['capture_binding'] = context
    if result['transformation']['native_codec']:
        result['transformation']['native_codec']['capture_binding'] = context
    return result
