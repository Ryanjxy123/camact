"""Recognize the observed dated response for the user-authorized model family.

This maps only response metadata. New request model names stay unchanged.
"""
REQUEST_MODEL = 'deepseek-v4.1-flash'
OBSERVED_RESPONSE_MODEL = 'DeepSeek-V4.1-Flash-1017'


def install_shared(cli):
    original = cli._provider_model_aliases

    def aliases(requested_model):
        values = dict(original(requested_model))
        if requested_model == REQUEST_MODEL:
            values[OBSERVED_RESPONSE_MODEL] = REQUEST_MODEL
        return values

    cli._provider_model_aliases = aliases



def install(cli):
    install_shared(cli)
    previous=cli._provider_model_aliases
    def aliases(requested):
        result=dict(previous(requested))
        if requested=='deepseek-v4.1-flash':
            # Observed in real 200 responses to unchanged requests on the same
            # frozen relay; never used as a request alias or fallback model.
            result['deepseek-v4-1-flash-261017']=requested
        return result
    cli._provider_model_aliases=aliases
