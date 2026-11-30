"""Transport-only constrained decoding of the Canonical Judge response schema."""
import copy
import json


def constrain(body):
    """Derive exact IDs/fields/allowed values from the unchanged request rubric.

    Does not parse, repair or fabricate a response, supply decisions, or change
    prompts. The real provider must generate a response accepted unchanged by
    Canonical validation. Explicit opt-in is limited to malformed-ID recovery.
    """
    content=body['messages'][1]['content'][0]['text']
    document=json.loads(content[content.index('{'):])
    criteria=document['evaluator_reference']['criteria']
    if len(criteria)!=1:
        raise ValueError('Constrained recovery supports one exact criterion per request')
    criterion=criteria[0]; values=criterion.get('score_values',[0,1])
    if values not in ([0,1],[0,0.5,1]):raise ValueError('Unsupported canonical score values')
    decision={'score':{'type':'number','enum':values}} if values==[0,0.5,1] else {'pass':{'type':'boolean'}}
    properties={'criterion_id':{'type':'string','enum':[criterion['criterion_id']]},**decision,
        'evidence_refs':{'type':'array','minItems':1,'items':{'type':'string','minLength':1}},
        'reason':{'type':'string','minLength':1}}
    schema={'type':'object','properties':{'criterion_results':{'type':'array','minItems':1,'maxItems':1,
        'items':{'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}}},
        'required':['criterion_results'],'additionalProperties':False}
    result=copy.deepcopy(body)
    result['response_format']={'type':'json_schema','json_schema':{'name':'canonical_criterion_result','strict':True,'schema':schema}}
    return result
