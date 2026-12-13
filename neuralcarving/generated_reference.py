"""Generated-reference inference using the shared normal-generation pipeline."""
from neuralcarving.infer import run as _run


def run(arguments):
    """Use the prepared generated normal image and record its conversion provenance."""
    return _run(arguments, generated_reference=True)
