import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
import torch

from quantkit_p45.training_rows import read_training_rows


@dataclass
class FreeformHandoff:
    """Preparation from a route that returned before changing the model or rows."""

    rows: tuple[int, object, list] | None = None
    teacher: tuple[torch.nn.Module, object, float | None] | None = None


def freeform_training_inputs(task, seed, log, handoff=None):
    cached = None if handoff is None else handoff.rows
    if handoff is not None:
        handoff.rows = None
    if cached is not None and cached[0] == seed:
        _, tokenizer, examples = cached
        log(f'freeform handoff: reused {len(examples)} tokenized training rows')
        return tokenizer, examples
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tokenizer, max_tokens=None, max_len=2048,
                                   seed=seed, exclude=task.calibration_path, log=log)
    return tokenizer, examples

def _text(v) -> str:
    return '' if v is None else str(v)

def instruct_text(row: dict, dt: dict) -> str | None:
    out = _text(row.get(dt.get('field_output') or 'output'))
    if not out:
        return None
    ins = _text(row.get(dt.get('field_instruction') or 'instruction'))
    inp = _text(row.get(dt.get('field_input') or 'input'))
    if inp:
        fmt = dt.get('format') or ('{instruction} {input}' if dt.get('field_input') else '{instruction}')
    else:
        fmt = dt.get('no_input_format') or '{instruction}'
    sys_field = dt.get('field_system') or 'system'
    system = _text(row[sys_field]) if sys_field in row else _text(dt.get('system_prompt'))
    sys_fmt = dt.get('system_format') or '{system}'
    prefix = sys_fmt.format(system=system) if system else ''
    try:
        prompt = prefix + fmt.format(instruction=ins, input=inp)
    except (KeyError, IndexError, ValueError):
        prompt = prefix + ins + (' ' + inp if inp else '')
    return prompt + out

def _norm(s: str) -> str:
    return ' '.join(s.split()).casefold()

class CalibrationIndex:
    MIN_SUP = 20

    def __init__(self, path, tokenizer):
        rows = json.loads(Path(path).read_text())['examples']
        self.tok, self.bos = (tokenizer, getattr(tokenizer, 'bos_token_id', None))
        self.ids = set()
        for e in rows:
            self.ids.add(self._key(e['input_ids']))
        self.text = {_norm(t) for t in tokenizer.batch_decode([e['input_ids'] for e in rows], skip_special_tokens=True)}
        sup = tokenizer.batch_decode([[t for t, l in zip(e['input_ids'], e['labels']) if l != -100] for e in rows], skip_special_tokens=True)
        self.sup = {x for x in map(_norm, sup) if len(x) >= self.MIN_SUP} if os.environ.get('SN56_CALIB_MATCH_ANSWER', '0') == '1' else set()
        self.n = len(rows)

    def _key(self, ids) -> tuple:
        ids = list(ids)
        return tuple(ids[1:] if ids and self.bos is not None and (ids[0] == self.bos) else ids)

    def mask(self, ids_list: list, labels_list: list | None=None) -> list[bool]:
        full = self.tok.batch_decode(ids_list, skip_special_tokens=True) if self.text else [''] * len(ids_list)
        sup = self.tok.batch_decode([[t for t, l in zip(x, y) if l != -100] for x, y in zip(ids_list, labels_list)], skip_special_tokens=True) if labels_list is not None and self.sup else [''] * len(ids_list)
        out = []
        for x, f, u in zip(ids_list, full, sup):
            u, f = (_norm(u), _norm(f))
            hit = self._key(x) in self.ids or f in self.text or (len(u) >= self.MIN_SUP and u in self.sup)
            if not hit and labels_list is None:
                hit = any((f.endswith(c) for c in self.sup))
            out.append(hit)
        return out

def _exclusion(exclude, tokenizer, log):
    if exclude is None:
        return None
    try:
        if isinstance(exclude, CalibrationIndex):
            return exclude
        if not Path(exclude).exists():
            return None
        return CalibrationIndex(exclude, tokenizer)
    except Exception as e:
        (log or print)(f'calibration exclusion unavailable ({type(e).__name__}: {e})')
        return None

def _report(log, n_drop: int, n_all: int, n_cal: int) -> None:
    (log or print)(f'train examples matching a calibration row: {n_drop} of {n_all} dropped ({n_cal} calibration rows)')

def load_samples(train_path: Path, dataset_type: dict, tokenizer, max_tokens: int=200000, max_len: int=2048, seed: int=0, exclude=None, log=None) -> list[torch.Tensor]:
    idx = _exclusion(exclude, tokenizer, log)
    dropped = 0
    rows = read_training_rows(train_path)
    random.Random(seed).shuffle(rows)
    samples, total = ([], 0)
    for row in rows:
        if total >= max_tokens:
            break
        text = None
        msgs = row.get(dataset_type.get('chat_column') or 'conversations') if isinstance(row, dict) else None
        if isinstance(msgs, list) and getattr(tokenizer, 'chat_template', None):
            try:
                text = tokenizer.apply_chat_template(msgs, tokenize=False)
            except Exception:
                text = None
        if text is None and isinstance(row, dict):
            text = instruct_text(row, dataset_type)
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=True)[:max_len]
        if len(ids) < 8:
            continue
        if idx is not None and idx.mask([ids])[0]:
            dropped += 1
            continue
        samples.append(torch.tensor([ids]))
        total += len(ids)
    if idx is not None:
        _report(log, dropped, dropped + len(samples), idx.n)
    return samples

def calibration_samples(examples: list[dict], max_tokens: int) -> list[torch.Tensor]:
    out, total = ([], 0)
    for e in examples:
        if total >= max_tokens:
            break
        out.append(torch.tensor([e['input_ids']]))
        total += len(e['input_ids'])
    return out

def is_chat(dataset_type: dict) -> bool:
    return any((dataset_type.get(k) is not None for k in ('chat_template', 'chat_column', 'chat_role_field', 'chat_content_field')))

class _ChatTok:

    def __init__(self, tok, name: str | None):
        own = getattr(tok, 'chat_template', None)
        own = own.get('default') if isinstance(own, dict) else own
        choice = name or 'tokenizer_default'
        if choice == 'tokenizer_default' or (choice.startswith('tokenizer_default_fallback_') and own):
            tpl = own
        else:
            choice = choice.removeprefix('tokenizer_default_fallback_')
            tpl = (Path(__file__).parent / 'assets' / f'{choice}.jinja').read_text(encoding='utf-8')
        if not tpl:
            raise ValueError(f'no chat template for {name!r}')
        self.tok, self.tpl = (tok, tpl)

    def render(self, messages, add_generation_prompt):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, chat_template=self.tpl)

    def encode_with_offsets(self, text):
        e = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return (list(e['input_ids']), [(int(a), int(b)) for a, b in e['offset_mapping']])

def chat_example(ct: '_ChatTok', row: dict, dt: dict, rule: str='turn_end'):
    from quantkit_r3.chat_labels import ChatLabelSkip, chat_messages, chat_role_map, conversation_with_row_system, label_chat, label_chat_as_text_eval
    try:
        ms = chat_messages(row, dt.get('chat_column') or 'conversations', dt.get('chat_role_field') or 'role', dt.get('chat_content_field') or 'content', chat_role_map(dt.get('chat_user_reference'), dt.get('chat_assistant_reference')))
        if rule == 'text_eval':
            out = label_chat_as_text_eval(ct, conversation_with_row_system(row, ms), ct.tok.eos_token_id)
            return None if out is None or all((l == -100 for l in out[1][1:])) else out
        lab = label_chat(ct, ms)
    except Exception:
        return None
    return None if isinstance(lab, ChatLabelSkip) else (lab.input_ids, lab.labels)

def turn_end_ids(ct: '_ChatTok') -> list[int]:
    from quantkit_r3.chat_labels import SENTINEL
    text = ct.render([{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': SENTINEL}], add_generation_prompt=False)
    tail = text.split(SENTINEL, 1)[1] if SENTINEL in text else ''
    return ct.encode_with_offsets(tail)[0] if tail else []

def chat_rule(ct: '_ChatTok', log=None) -> str:
    import os
    from quantkit_r3.chat_labels import detect_rule
    forced = os.environ.get('SN56_CHAT_RULE')
    if forced in ('turn_end', 'text_eval'):
        return forced
    path = os.environ.get('QUANT_CALIBRATION_PATH')
    if path and 'SN56_CACHE_ROOT' in os.environ and path.startswith('/cache/'):
        path = str(Path(os.environ['SN56_CACHE_ROOT']) / path[len('/cache/'):])
    rule, why = ('turn_end', 'no calibration rows')
    if path and Path(path).exists():
        try:
            ex = json.loads(Path(path).read_text()).get('examples', [])
            rule, why = (detect_rule(ex, turn_end_ids(ct), ct.tok.eos_token_id), f'detected from {len(ex)} calibration rows')
        except Exception as e:
            why = f'calibration rows unreadable ({type(e).__name__})'
    if log:
        log(f'chat labels: {rule} rule ({why})')
    return rule
_W: dict = {}

def _chat_init(tok_dir, dt, rule='turn_end'):
    from transformers import AutoTokenizer
    _W['ct'], _W['dt'], _W['rule'] = (_ChatTok(AutoTokenizer.from_pretrained(tok_dir), dt.get('chat_template')), dt, rule)

def _chat_rows(rows):
    return [chat_example(_W['ct'], r, _W['dt'], _W['rule']) for r in rows]

def chat_examples(rows, tokenizer, dt, max_len, max_tokens=None, workers=None):
    import os
    tok_dir = getattr(tokenizer, 'name_or_path', '')
    workers = min(16, len(os.sched_getaffinity(0))) if workers is None else workers
    ct = _ChatTok(tokenizer, dt.get('chat_template'))
    rule = chat_rule(ct, log=lambda m: print(f'[quantkit_r3] {m}', flush=True))
    chunks = [rows[k:k + 200] for k in range(0, len(rows), 200)]
    res, total = ([], 0)

    def take(part):
        nonlocal total
        for e in part:
            if e is not None and len(e[0]) <= max_len and any((x != -100 for x in e[1][1:])):
                res.append(e)
                total += len(e[0])
        return max_tokens is not None and total >= max_tokens
    if workers > 1 and len(chunks) > 4:
        import multiprocessing as mp
        me = mp.current_process()
        was = me._config.get('daemon')
        me._config['daemon'] = False
        try:
            with mp.get_context('spawn').Pool(workers, _chat_init, (tok_dir, dt, rule)) as pool:
                for part in pool.imap(_chat_rows, chunks):
                    if take(part):
                        break
        finally:
            if was:
                me._config['daemon'] = was
    else:
        for c in chunks:
            if take([chat_example(ct, r, dt, rule) for r in c]):
                break
    return res

def supervised_examples(train_path: Path, dataset_type: dict, tokenizer, max_tokens: int | None=None, max_len: int=4096, seed: int=0, exclude=None, log=None) -> list[tuple[list[int], list[int]]]:
    res = _supervised_examples(train_path, dataset_type, tokenizer, max_tokens, max_len, seed)
    idx = _exclusion(exclude, tokenizer, log)
    if idx is None or not res:
        return res
    hit = []
    for k in range(0, len(res), 2000):
        part = res[k:k + 2000]
        hit += idx.mask([x for x, _ in part], [y for _, y in part])
    kept = [e for e, h in zip(res, hit) if not h]
    _report(log, len(res) - len(kept), len(res), idx.n)
    return kept

def _supervised_examples(train_path, dataset_type, tokenizer, max_tokens, max_len, seed):
    rows = read_training_rows(train_path)
    random.Random(seed).shuffle(rows)
    if is_chat(dataset_type):
        return chat_examples(rows, tokenizer, dataset_type, max_len, max_tokens)
    pairs = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        out = _text(row.get(dataset_type.get('field_output') or 'output'))
        full = instruct_text(row, dataset_type)
        if out and full and full.endswith(out):
            pairs.append((full[:len(full) - len(out)], out))
    res, total = ([], 0)
    for k in range(0, len(pairs), 2000):
        part = pairs[k:k + 2000]
        pi = tokenizer([a for a, _ in part], add_special_tokens=True)['input_ids']
        ci = tokenizer([b for _, b in part], add_special_tokens=True)['input_ids']
        for (a, _), x, y in zip(part, pi, ci):
            x = x if a else []
            if y and y[0] == tokenizer.bos_token_id:
                y = y[1:]
            if tokenizer.eos_token_id is not None and (not y or y[-1] != tokenizer.eos_token_id):
                y = y + [tokenizer.eos_token_id]
            if len(x) + len(y) > max_len:
                continue
            labels = [-100] * len(x) + y
            if not any(label != -100 for label in labels[1:]):
                continue
            res.append((x + y, labels))
            total += len(x) + len(y)
        if max_tokens is not None and total >= max_tokens:
            break
    return res
