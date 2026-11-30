"""Byte-identical original image input and independent HTTP-body verification."""
import base64
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
from benchmark.paths import dataset_root
from .config import FORBIDDEN
from harness.hipporag2.common import read, write, sha


def evidence_text(results):
    return ('Retrieved Memory Evidence\n'
        'The following frozen captions and their original images were retrieved once for the initial request. '
        'Each image is associated with its Image ID and retrieval rank. '
        'Use this evidence to complete the current Task with the available business tools.\n'+
        '\n'.join(f"Rank: {r['rank']}\nImage ID: {r['image_id']}\nCaption: {r['caption']}\n" for r in results))


def image_payload(row,user):
    path=dataset_root()/'users'/user/'base_memory/images'/row['image_id']
    path=path.resolve(strict=True)
    expected=(dataset_root()/'users'/user/'base_memory/images').resolve(strict=True)
    if path.parent!=expected or path.name!=row['image_id']:
        raise ValueError('Image escaped frozen canonical mapping')
    payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if digest!=row['image_sha256']:
        raise ValueError('Original image differs from frozen source hash')
    with Image.open(io.BytesIO(payload)) as im:
        fmt=im.format; size=im.size
        im.verify()
    mime={'JPEG':'image/jpeg','PNG':'image/png','WEBP':'image/webp','GIF':'image/gif'}.get(fmt)
    if mime is None:
        raise ValueError('Unsupported original image format: '+str(fmt))
    if fmt=='GIF':
        with Image.open(io.BytesIO(payload)) as im:
            if getattr(im,'n_frames',1)>1:
                raise ValueError('Animated GIF needs explicit provider support')
    return {'type':'image_url','image_url':{'url':f'data:{mime};base64,'+base64.b64encode(payload).decode()}}, {
        'image_id':row['image_id'],'source_path':str(path),'source_sha256':digest,
        'payload_sha256':digest,'source_bytes':len(payload),'payload_bytes':len(payload),
        'format':fmt,'mime':mime,'width':size[0],'height':size[1],'adaptation':'none_original_bytes'}


def build(results,session,user):
    session=Path(session)
    text=evidence_text(results)
    blocks=[{'type':'text','text':text}]
    images=[]; seen={}; mapping=[]
    try:
        for row in results:
            ident=row['image_id']
            if ident not in seen:
                block,proof=image_payload(row,user)
                blocks.append({'type':'text','text':f"Original image — Rank: {row['rank']}; Image ID: {ident}"})
                blocks.append(block)
                seen[ident]=len(images)
                proof['initial_content_block_index']=len(blocks)-1
                images.append(proof)
            elif images[seen[ident]]['source_sha256']!=row['image_sha256']:
                raise ValueError('One Image ID maps to inconsistent payloads')
            mapping.append({k:row[k] for k in ('rank','document_id','image_id','caption','image_sha256')})
    except Exception as exc:
        write(session/'multimodal_mapping_failure.json',{'error_type':type(exc).__name__,
            'reason':str(exc),'all_retrieval_results':results,'completed_images':images})
        raise
    manifest={'images':images,'passage_to_image':mapping,'unique_images':len(images),
        'retrieved_passages':len(results),'all_valid_unique_images_included':len(seen)==len(set(r['image_id'] for r in results)),
        'image_tokens_estimated':False,'date_location_injected':False,'initial_injection_only':True,
        'content_structure':[{'type':b['type'],**({'text':b['text']} if b['type']=='text' else {})} for b in blocks]}
    write(session/'multimodal_initial_context.json',manifest)
    write(session/'retrieved_context.json',{'text':text,'fields':['rank','image_id','caption'],
        'date_location_injected':False,'text_is_image_view':False,'actual_original_images_included':True})
    return blocks,manifest


def inspect_body(body,manifest,tools,text):
    if body.get('tools')!=tools:
        raise ValueError('Actual Agent Tool Manifest changed')
    names={r['function']['name'] for r in body.get('tools',[])}
    if names & FORBIDDEN:
        raise ValueError('Forbidden album/CamRoll tools in actual model request')
    found=[]
    text_found=False
    def walk(value,path='$'):
        nonlocal text_found
        if isinstance(value,str):
            text_found |= text in value
        elif isinstance(value,list):
            for i,x in enumerate(value):walk(x,f'{path}[{i}]')
        elif isinstance(value,dict):
            if value.get('type')=='image_url':
                url=value['image_url']['url']
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Non-payload image input')
                payload=base64.b64decode(url.split(',',1)[1],validate=True)
                found.append({'json_path':path,'payload_sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)})
            else:
                for k,x in value.items():walk(x,path+'.'+k)
    walk(body.get('messages'),'$.messages')
    expected=[(r['payload_sha256'],r['payload_bytes']) for r in manifest['images']]
    actual=[(r['payload_sha256'],r['bytes']) for r in found]
    if actual!=expected or not text_found:
        raise ValueError('Actual Agent request lost, reordered or altered initial image evidence')
    return {'tool_schema_exact':True,'evidence_retained':True,'all_original_images_present':True,
        'image_count':len(found),'images':found,'tool_names':sorted(names),
        'request_body_bytes':len(json.dumps(body,ensure_ascii=False).encode())}
