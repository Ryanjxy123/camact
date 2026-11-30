"""Exact, bounded replay of complete-frame FFmpeg intermediates and canvases.

Captured programs are parsed as data, never executed. Only the fixed binary,
reviewed full-frame filters and local album/workspace inputs may be replayed.
"""
from __future__ import annotations

import ast
import copy
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageStat

from .visual_native_exact import _checked_context, _content_identity
from .visual_provenance import digest

from benchmark.paths import project_path

FFMPEG = project_path(os.environ.get('CAMACT_FFMPEG', '/usr/bin/ffmpeg'))
FFMPEG_SHA = '36d94a605d612e4090d1b8aec889d0c0801c6eafb1593c90f5c0dfd2e2966a45'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
TEMPLATES = (
    ('scale=160:100:force_original_aspect_ratio=decrease,pad=160:125:(ow-iw)/2:0:white',
     'drawtext=fontfile='+FONT+":text='{label}':x=2:y=103:fontsize=11:fontcolor=black", 'filename'),
    ('scale=160:110:force_original_aspect_ratio=decrease,pad=160:130:(ow-iw)/2:0:white',
     'drawtext=fontfile='+FONT+':text={label}:x=5:y=112:fontsize=14:fontcolor=black', 'index'),
    ('scale=200:140:force_original_aspect_ratio=decrease,pad=200:160:(ow-iw)/2:0:white',
     "drawtext=text='{label}':x=2:y=142:fontsize=13:fontcolor=black", 'filename'),
    ('scale=150:110:force_original_aspect_ratio=decrease,pad=150:130:(ow-iw)/2:0:white',
     "drawtext=text='{label}':x=2:y=112:fontsize=12:fontcolor=black", 'filename'),
    ('scale=150:100:force_original_aspect_ratio=decrease,pad=150:100:(ow-iw)/2:(oh-ih)/2:white', '', None),
    ('scale=160:110:force_original_aspect_ratio=decrease,pad=160:110:(ow-iw)/2:(oh-ih)/2:white', '', None),
)
WINE_TAIL = 'pad=150:120:0:0:white,drawtext=fontfile='+FONT+":text='%{n}':x=5:y=103:fontsize=12:fontcolor=black,"
_CACHE = {}
_SIGNATURES = {}
_CONTACT_SHEETS = {}


def reject_contact_sheet(data, context, requests):
    """Prove a transmitted ordinary thumbnail grid, without awarding views.

    This is a negative observation, not a source-image identity claim. Require
    a successful, runner-paired producer, retained small tiles, exact complete
    canvas replay, and exact transmitted bytes through the pinned native codec.
    A filename, approximate raster match, or unexecuted recipe cannot qualify.
    """
    if not _checked_context(context) or context.get('producer',{}).get('family')!='codex':
        return None
    from .visual_native_exact import replay_source
    root=Path(context['capture_root'])
    if not (root/'native-events.json').is_file():
        return None
    origins=[o for o in context.get('native_tool_results',[]) if o.get('producer_success') is True
        and o.get('producer_sequence',10**10)<context['request_sequence']
        and o.get('native_tool',{}).get('name')=='view_image']
    paths={o.get('native_tool',{}).get('input',{}).get('path') for o in origins}
    if len(paths)!=1:
        return None
    path=next(iter(paths));source=_local_asset(root,path)
    if source is None or source.stat().st_size>20_000_000:
        return None
    native_before=min(o['producer_sequence'] for o in origins)
    with Image.open(io.BytesIO(data)) as image:
        transmitted_size=list(image.size)
    for request,tool,command in reversed(list(_commands(requests,native_before))):
        if not any(r['native_tool_id']==tool.get('id') for r in request.get('_terminal_native_results',[])):
            continue
        for argv in _argvs(command):
            if not argv or argv[-1]!=path:
                continue
            filt=_argument(argv,'-vf')
            if not filt or not re.fullmatch(r'tile=\d{1,2}x\d{1,2}',filt):
                continue
            cols,rows=map(int,filt[5:].split('x'))
            inputs=_recipe_inputs(root,argv)
            if inputs is None or cols*rows<2:
                continue
            mode,tiles=inputs
            if len(tiles)<2:
                continue
            sizes=[]
            for tile in tiles:
                with Image.open(tile) as image:
                    sizes.append(image.size)
            if any(max(size)>256 for size in sizes):
                continue
            with Image.open(source) as canvas:
                if canvas.size!=(sizes[0][0]*cols,sizes[0][1]*rows):
                    continue
            dependencies=(_content_identity(source),tuple(_content_identity(p) for p in tiles),
                _content_identity(FFMPEG),_content_identity(root/'native-events.json'),
                digest(command.encode()),digest(data))
            if dependencies not in _CONTACT_SHEETS:
                with tempfile.TemporaryDirectory(prefix='camact-contact-sheet-negative-') as temporary:
                    replayed=_canvas(mode,tiles,filt,Path(temporary))
                if replayed is None or replayed!=source.read_bytes():
                    continue
                codec=None
                if replayed!=data:
                    codec=replay_source(source,transmitted_size,digest(data),context)
                    if not codec or codec.get('verification')!='encoded_sha256_exact':
                        continue
                _CONTACT_SHEETS[dependencies]=dict(image_ids=[],
                    identity_route='verified_non_original_contact_sheet',
                    provenance_reason='ordinary_thumbnail_grid_is_not_individual_original_view',
                    transformation=dict(verification='encoded_sha256_exact_negative_observation',
                        retained_canvas_sha256=digest(replayed),payload_sha256=digest(data),
                        filter=filt,tile_dimensions=list(sizes[0]),tile_count=len(tiles),
                        recipe_request_id=request['id'],recipe_tool_id=tool['id'],
                        command_sha256=digest(command.encode()),native_codec=codec,
                        original_image_view_credit=False))
            return copy.deepcopy(_CONTACT_SHEETS[dependencies])
    return None


def _run(arguments, output):
    if _content_identity(FFMPEG)[1] != FFMPEG_SHA:
        return None
    result = subprocess.run([str(FFMPEG), '-nostdin', '-loglevel', 'error',
        *arguments, '-frames:v', '1', '-y', str(output)], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=40, check=False,
        env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'})
    return output.read_bytes() if result.returncode == 0 and output.is_file() else None


def _local_asset(root, name):
    if not isinstance(name, str) or not name.startswith('/tmp/') or '..' in Path(name).parts:
        return None
    base = (root/'workspace').resolve()
    path = base / name.removeprefix('/tmp/')
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base):
        return None
    return path


def _value(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        # Only simple captured labels/paths are candidates. Exact replay remains
        # necessary; expressions are never evaluated.
        return ''.join(n.value if isinstance(n,ast.Constant) else '{label}' for n in node.values)
    return '{dynamic}'


def _argvs(command):
    # Python subprocess argv, without interpreting any Python or shell code.
    for body in re.findall(r"<<'PY'\n(.*?)\nPY(?:\n|$)", command, re.S):
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node,ast.List) and node.elts and _value(node.elts[0]) == 'ffmpeg':
                yield [_value(n) for n in node.elts]
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=';&|')
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return
    starts = [i for i,w in enumerate(words) if w in {'ffmpeg','/usr/bin/ffmpeg'}]
    for start in starts:
        end = next((i for i in range(start+1,len(words)) if words[i] in {';','|','||','&&','done;'}),len(words))
        yield words[start:end]


def _argument(argv, flag):
    try:
        return argv[argv.index(flag)+1]
    except (ValueError,IndexError):
        return None


def _filters(command):
    for argv in _argvs(command):
        filt = _argument(argv,'-vf')
        if filt:
            yield filt


def _sources_filter(template, command):
    marker, tail, kind = template
    allowed = marker + (','+tail if tail else '')
    # Normalize only the text label field. Extra filters, crop, rotation and
    # labels drawn inside the source rectangle cannot match a complete template.
    for filt in _filters(command):
        normalized = re.sub(r'(?<=:text=)(?:\$f|\$i|\{label\})', '{label}', filt)
        normalized = normalized.replace("text='$f'", "text='{label}'")
        if normalized == allowed:
            return True
    return False


def _commands(requests, sequence):
    for request in requests:
        if not request.get('success') or request['sequence'] >= sequence:
            continue
        for tool in request['response']['tools']:
            args = tool.get('input',{})
            command = args.get('cmd','') if isinstance(args,dict) else ''
            if tool.get('name') == 'exec_command' and isinstance(command,str) and 'ffmpeg' in command:
                yield request,tool,command


def _geometry(template, size):
    scale,pad,*_ = template[0].split(',')
    sw,sh = map(int,re.match(r'scale=(\d+):(\d+):',scale).groups())
    pw,ph = map(int,re.match(r'pad=(\d+):(\d+):',pad).groups())
    # The captured JPEG inputs use 4:2:0; FFmpeg rounds the requested padded
    # canvas to chroma-aligned dimensions (125 becomes 124). All image content
    # ends above the label strip. Exact encoding below verifies that rounding.
    pw,ph = pw//2*2,ph//2*2
    ratio = min(sw/size[0],sh/size[1])
    width,height = round(size[0]*ratio),round(size[1]*ratio)
    y = (ph-height)//2 if '(oh-ih)/2' in pad else 0
    return pw,ph,((pw-width)//2,y,(pw-width)//2+width,y+height)


def _signature(path):
    key = _content_identity(path)
    if key not in _SIGNATURES:
        with Image.open(path) as im:
            _SIGNATURES[key] = im.size,im.convert('RGB').resize((24,24),Image.Resampling.BOX)
    return _SIGNATURES[key]


def _recipe_inputs(root, argv):
    value = _argument(argv,'-i')
    if not value or not value.startswith('/tmp/'):
        return None
    if _argument(argv,'-f') == 'concat':
        listing = _local_asset(root,value)
        if listing is None or listing.stat().st_size > 100000:
            return None
        names = []
        for line in listing.read_text().splitlines():
            match = re.fullmatch(r"file '(/tmp/[A-Za-z0-9_./-]+\.(?:jpg|png))'",line)
            if not match:
                return None
            names.append(match[1])
        paths = [_local_asset(root,n) for n in names]
        mode = 'concat'
    elif re.fullmatch(r'/tmp/[A-Za-z0-9_./-]+/(?:\*|%03d)\.(?:jpg|png)',value):
        parent = root/'workspace'/str(Path(value).parent).removeprefix('/tmp/')
        if '..' in parent.parts or not parent.resolve().is_relative_to((root/'workspace').resolve()):
            return None
        paths = sorted(parent.glob('*'+Path(value).suffix))
        paths = [p if _local_asset(root,'/tmp/'+str(p.relative_to(root/'workspace'))) else None for p in paths]
        mode = 'glob' if '*' in value else 'number'
        if mode == 'number' and any(p is None or p.stem != f'{i:03d}' for i,p in enumerate(paths)):
            return None
    else:
        return None
    if not paths or len(paths)>240 or any(p is None for p in paths):
        return None
    return mode,paths


def _canvas(mode, tiles, filt, work, replacement=None):
    folder = work/'inputs'
    folder.mkdir(exist_ok=True)
    for p in folder.iterdir():
        p.unlink()
    paths=[]
    for i,tile in enumerate(tiles):
        local = folder/f'{i:03d}{tile.suffix}'
        local.symlink_to((replacement[1] if replacement and replacement[0]==i else tile).resolve())
        paths.append(local)
    if mode == 'concat':
        listing = work/'concat.txt'
        listing.write_text(''.join("file '"+str(p)+"'\n" for p in paths))
        args = ['-f','concat','-safe','0','-i',str(listing)]
    elif mode == 'number':
        args = ['-framerate','1','-i',str(folder/('%03d'+tiles[0].suffix))]
    else:
        args = ['-pattern_type','glob','-i',str(folder/('*'+tiles[0].suffix))]
    return _run([*args,'-vf',filt],work/'canvas.jpg')


def _members(tiles, template, originals, selected, work, final=None):
    members=[]
    facts={name:_signature(p) for name,p in originals.items()}
    for name in sorted(selected & originals.keys()):
        size,signature=facts[name]
        width,height,rect=_geometry(template,size)
        for index,tile in enumerate(tiles):
            with Image.open(tile) as im:
                if im.size != (width,height):
                    continue
                actual=im.convert('RGB').crop(rect).resize((24,24),Image.Resampling.BOX)
            if max(ImageStat.Stat(ImageChops.difference(signature,actual)).mean)>12:
                continue
            label=name if template[2]=='filename' else str(int(tile.stem)) if tile.stem.isdigit() else ''
            if template[2]=='index' and not label:
                continue
            filt=template[0]+(','+template[1].format(label=label) if template[1] else '')
            replayed=_run(['-i',str(originals[name]),'-vf',filt],work/('member'+tile.suffix))
            if replayed!=tile.read_bytes():
                continue
            # Uniqueness is checked against the whole current album. Labels are
            # held constant so their names cannot disambiguate similar images.
            ambiguous=[]
            alternatives=0
            for other,(other_size,other_signature) in facts.items():
                if other==name:
                    continue
                if max(ImageStat.Stat(ImageChops.difference(other_signature,signature)).mean)>12:
                    continue
                alternatives+=1
                alternative=work/('alternative'+tile.suffix)
                encoded=_run(['-i',str(originals[other]),'-vf',filt],alternative)
                if encoded==replayed or (encoded and final and
                        _canvas(*final[:3],work,replacement=(index,alternative))==final[3]):
                    ambiguous.append(other)
            if ambiguous:
                continue
            members.append(dict(image_id=name,original_sha256=_content_identity(originals[name])[1],
                intermediate_sha256=digest(replayed),intermediate_path=str(tile),filter=filt,
                tile_index=index,visible_source_fraction=1.0,alternative_album_sources_tested=alternatives))
    # More than one tile is fine; each source remains one image identity.
    return members


def prove(data, context, requests, originals, required):
    if not _checked_context(context) or context.get('producer',{}).get('family')!='codex':
        return None
    root=Path(context['capture_root'])
    origins=[o for o in context.get('native_tool_results',[]) if o.get('producer_success') is True
        and o.get('producer_sequence',10**10)<context['request_sequence']
        and o.get('native_tool',{}).get('name')=='view_image']
    paths={o.get('native_tool',{}).get('input',{}).get('path') for o in origins}
    if len(paths)!=1:
        return None
    path=next(iter(paths)); source=_local_asset(root,path)
    if source is None or source.stat().st_size>20_000_000 or source.read_bytes()!=data:
        return None
    commands=list(_commands(requests,min(o['producer_sequence'] for o in origins)))
    selected=set(required or originals)
    # Every dependency is revalidated before cache reuse, including all album
    # sources (uniqueness), retained intermediates, Native receipt and context.
    base=(str(root),path,digest(data),tuple(sorted(selected)),
        tuple((n,_content_identity(p)) for n,p in sorted(originals.items())),
        tuple((r['id'],t['id'],digest(c.encode())) for r,t,c in commands),
        _content_identity(root/'native-events.json') if (root/'native-events.json').is_file() else None,
        _content_identity(FFMPEG))
    with tempfile.TemporaryDirectory(prefix='camact-ffmpeg-proof-') as temporary:
        work=Path(temporary)
        for producer,tool,command in reversed(commands):
            if not any(row['native_tool_id']==tool.get('id') for row in producer.get('_terminal_native_results',[])):
                continue
            for argv in _argvs(command):
                if path not in argv:
                    continue
                filt=_argument(argv,'-vf')
                if not filt or not re.fullmatch(r'(?:'+re.escape(WINE_TAIL)+r')?tile=\d{1,2}x\d{1,2}',filt):
                    continue
                inputs=_recipe_inputs(root,argv)
                if inputs is None:
                    continue
                mode,tiles=inputs
                cols,rows=map(int,re.search(r'tile=(\d+)x(\d+)',filt).groups())
                with Image.open(tiles[0]) as im:
                    width,height=im.size
                final_height=120 if filt.startswith(WINE_TAIL) else height
                with Image.open(io.BytesIO(data)) as canvas:
                    if canvas.size!=(width*cols,final_height*rows):
                        continue
                dependency=base+(filt,tuple(_content_identity(p) for p in tiles))
                if dependency in _CACHE:
                    return copy.deepcopy(_CACHE[dependency])
                if _canvas(mode,tiles,filt,work)!=data:
                    continue
                for template in TEMPLATES:
                    matches=[(r,t,c) for r,t,c in commands if _sources_filter(template,c)]
                    if not matches:
                        continue
                    members=_members(tiles[:cols*rows],template,originals,selected,work,
                                     final=(mode,tiles,filt,data))
                    if not members:
                        continue
                    for member in members:
                        i=member.pop('tile_index');x,y=i%cols*width,i//cols*final_height
                        member['payload_rectangle']=[x,y,x+width,y+height]
                    proof=_proof(data,members,filt,matches+[(producer,tool,command)],source)
                    _CACHE[dependency]=proof
                    return copy.deepcopy(proof)
        # A standalone complete-frame intermediate requires a captured supported
        # recipe and the same full encoding proof, without label overlays.
        for template in TEMPLATES:
            matches=[(r,t,c) for r,t,c in commands if _sources_filter(template,c)]
            if template[2] is not None or not matches:
                continue
            members=_members([source],template,originals,selected,work)
            if members:
                with Image.open(source) as im:
                    rectangle=[0,0,*im.size]
                for member in members:
                    member.pop('tile_index');member['payload_rectangle']=rectangle
                return _proof(data,members,template[0],matches,source)
    return None


def _proof(data,members,filt,commands,source):
    return dict(image_ids=sorted({m['image_id'] for m in members}),identity_route='verified_composite',
        transformation=dict(schema_version='camact.image_provenance.v1',
            verification='encoded_sha256_exact',payload_sha256=digest(data),replayed_sha256=digest(data),
            engine='fixed_ffmpeg_4_4_2',ffmpeg_sha256=FFMPEG_SHA,filter=filt,
            retained_asset_sha256=_content_identity(source)[1],members=members,
            captured_recipes=[dict(request_id=r['id'],request_sha256=r['request_sha256'],
                response_sha256=r['response_sha256'],native_tool_id=t['id'],command_sha256=digest(c.encode()))
                for r,t,c in commands],
            identity_note='Exact full-frame source encoding, unique album identity, complete canvas replay and prior captured recipe'))
