"""Choose freeform codec defaults from the task's published loss budget."""

from contextlib import contextmanager
import os


def manual_cpu_recipe():
    return any(os.environ.get(option) == '1' for option in (
        'SN56_FREEFORM_LOSSLESS_BF16', 'SN56_FREEFORM_LINEAR_GROUP_AFFINE',
        'SN56_FREEFORM_LINEAR_GROUP_SCALE_PLANES',
    )) or any(option in os.environ for option in (
        'SN56_FREEFORM_LINEAR_MANTISSA_BITS', 'SN56_FREEFORM_LINEAR_GROUP_BITS',
        'SN56_FREEFORM_LINEAR_GROUP_SIZE',
    ))


def published_nats(task):
    if (os.environ.get('SN56_RULES1228_CODECS') == '1' and not task.is_fixed and task.target is not None
            and os.environ.get('SN56_FREEFORM_CODE') != 'p45' and not manual_cpu_recipe()):
        return task.target.budget_nats
    return None


def use_portable_grouped(task):
    budget = published_nats(task)
    return budget is not None and budget <= 0.01


def train_after_grouped(task):
    # R3-8 uses late latent updates. The original grouped-only policy remains
    # available for explicit ablations and for configurations without them.
    default = '1' if os.getenv('SEP_R3_LATENT') == 'late' else '0'
    return os.getenv('SN56_R3_LOW_QAT', default) == '1' and use_portable_grouped(task)


def codec_defaults(task):
    budget = published_nats(task)
    if budget is None:
        return {}
    settings = {'SN56_E8_ODD_ABS': 'auto'}
    if budget <= 0.01:
        settings.update(SN56_BF16_ANS='1', SN56_AFFINE_ANS='1')
    elif budget >= 0.04:
        settings['SN56_E8_LAST_ROW'] = 'compare'
    return settings


@contextmanager
def apply_codec_defaults(task):
    defaults = {option: value for option, value in codec_defaults(task).items() if option not in os.environ}
    os.environ.update(defaults)
    try:
        yield defaults
    finally:
        for option in defaults:
            os.environ.pop(option, None)
