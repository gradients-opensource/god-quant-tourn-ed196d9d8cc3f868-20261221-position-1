import ast
import json
import re
_CLOSE = {'(': ')', '[': ']', '（': '）', '【': '】'}
_LINE_TOK = re.compile('(?m)^(?P<ind>[ \\t]*(?:[-*•][ \\t]+)?)(?P<b1>\\*\\*)?(?P<word>(?:Option|Choice|OPTION|CHOICE)[ \\t]+)?(?P<op>[\\(\\[（【]?)(?P<l>[A-Ja-j])(?P<cl>[\\)\\]）】]?)(?P<pu>[ \\t]?[.:：、．](?![\\w.])|[ \\t]+-(?=[ \\t]))?(?P<b2>\\*\\*)?(?P<sp>[ \\t]+)')
_IN_TOK = re.compile('(?:(?<=[\\s:;,])|^)(?P<op>[\\(\\[]?)(?P<l>[A-Ja-j])(?P<cl>[ ]?[\\)\\]])?(?P<pu>[.:](?![\\w.]))?(?P<sp>[ \\t]+)(?=\\S)', re.M)

def _sig(m, inline=False):
    op, cl, pu = (m.group('op') or '', (m.group('cl') or '').strip(), (m.group('pu') or '').strip())
    if op and _CLOSE[op] != cl:
        return None
    if not op and (not cl) and (not pu):
        return None
    if inline and (not op) and (not cl) and (pu not in ('.', ':')):
        return None
    b = '' if inline else (m.group('b1') or '') + '|' + (m.group('b2') or '') + '|' + (m.group('word') or '').strip().lower() + '|' + ('bullet' if m.group('ind').strip() else '')
    return (op, cl, pu, b, m.group('l').isupper())

def _consecutive(toks, min_len):
    runs = []
    by_sig = {}
    for m, s in toks:
        by_sig.setdefault(s, []).append(m)
    for s, ms in by_sig.items():
        cur = []
        for m in ms:
            l = m.group('l')
            if cur and ord(l) == ord(cur[-1].group('l')) + 1:
                cur.append(m)
            else:
                if len(cur) >= min_len:
                    runs.append(cur)
                cur = [m] if l in 'Aa' else []
        if len(cur) >= min_len:
            runs.append(cur)
    return runs

def _line_runs(text):
    toks = [(m, s) for m in _LINE_TOK.finditer(text) for s in [_sig(m)] if s is not None]
    return _consecutive(toks, 2)

def _inline_runs(text):
    runs = []
    pos = 0
    for line in text.split('\n'):
        toks = []
        for m in _IN_TOK.finditer(line):
            s = _sig(m, inline=True)
            if s is not None:
                toks.append((m, s))
        for run in _consecutive(toks, 3):
            runs.append([(pos + m.start(), pos + m.end(), m.group('l')) for m in run])
        pos += len(line) + 1
    return runs

def _closing_split(last, labels):
    pat = re.compile('(?<![A-Za-z])(?:' + '|'.join(map(re.escape, labels)) + ')(?![A-Za-z])')
    cands = [m.start() for m in re.finditer('(?<=[.!?:;])\\s+|\\s+(?=[A-Z][a-z]+\\b)', last)]
    for c in reversed(cands):
        rest = last[c:]
        if len(set(pat.findall(rest))) >= 2:
            return (last[:c], rest) if last[:c].strip() else (last, '')
    return (last, '')

def _build(text, spans, kind, style):
    labels = [l for _, _, l in spans]
    opts = [text[e:spans[i + 1][0] if i + 1 < len(spans) else len(text)] for i, (_, e, _) in enumerate(spans)]
    seps, body = ([], [])
    for o in opts[:-1]:
        s = o.rstrip('\n ') if kind == 'line' else o.rstrip(' \t,;')
        body.append(s)
        seps.append(o[len(s):])
    last = opts[-1]
    nl = last.find('\n')
    tail = last[nl:] if nl >= 0 else ''
    last = last[:nl] if nl >= 0 else last
    last, closing = _closing_split(last.rstrip(), labels)
    trail_ws = opts[-1][:nl if nl >= 0 else len(opts[-1])][len(last) + len(closing):]
    if kind == 'inline' and (not closing):
        core = last.rstrip(' \t,;')
        closing, last = (last[len(core):], core)
    body.append(last)
    if any((not b.strip() for b in body)):
        return None
    if kind == 'inline' and (not _inline_ok(body)):
        return None
    return {'prefix': text[:spans[0][0]], 'labels': labels, 'lead': [text[s:e] for s, e, _ in spans], 'opts': body, 'seps': seps, 'tail': closing + trail_ws + tail, 'style': style, 'kind': kind}
_GLUE = re.compile('(?i)(?:,|\\b(?:or|and|of|und|oder|et|ou|o|y|en|of|или|и))\\s*$')

def _balanced(o):
    return all((o.count(a) == o.count(b) for a, b in ('()', '[]', '{}'))) and o.count('$') % 2 == 0

def _inline_ok(body):
    if any((_GLUE.search(o) for o in body[:-1])) or body[-1].rstrip().endswith('?'):
        return False
    return all((_balanced(o) for o in body))

def _json_choices(text):
    t = text.strip()
    if not (t.startswith('{') and '"text"' in t and ('"label"' in t)) or len(t) > 20000:
        return None
    try:
        d = json.loads(t)
    except ValueError:
        return None
    if not (isinstance(d, dict) and isinstance(d.get('text'), list) and isinstance(d.get('label'), list)):
        return None
    tx, lb = (d['text'], d['label'])
    if not 2 <= len(tx) == len(lb) <= 10 or not all((isinstance(x, str) for x in tx + lb)) or json.dumps(d) != t:
        return None
    if len(set(lb)) != len(lb):
        return None
    return {'prefix': text[:text.index(t)], 'labels': list(lb), 'lead': [], 'opts': list(tx), 'seps': [], 'tail': text[text.index(t) + len(t):], 'style': 'json', 'kind': 'json', 'obj': d}

def _pydict(text):
    for st in reversed([m.start() for m in re.finditer("\\{'A': ", text)][-3:]):
        for k, ch in enumerate(text[st:st + 20000]):
            if ch != '}':
                continue
            frag = text[st:st + k + 1]
            try:
                d = ast.literal_eval(frag)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
            if isinstance(d, dict) and 2 <= len(d) <= 10 and (list(d) == [chr(65 + i) for i in range(len(d))]) and all((isinstance(v, str) for v in d.values())) and (repr(d) == frag):
                return {'prefix': text[:st], 'labels': list(d), 'lead': [], 'opts': list(d.values()), 'seps': [], 'tail': text[st + k + 1:], 'style': 'pydict', 'kind': 'pydict'}
            break
    return None

def _pylist(text):
    t = text.strip()
    if not (t.startswith('[') and t.endswith(']')) or len(t) > 20000:
        return None
    try:
        v = ast.literal_eval(t)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    if not (isinstance(v, list) and 2 <= len(v) <= 10 and all((isinstance(x, str) and x.strip() for x in v)) and (repr(v) == t)):
        return None
    return {'prefix': text[:text.index(t)], 'labels': [str(i) for i in range(len(v))], 'lead': [], 'opts': v, 'seps': [], 'tail': text[text.index(t) + len(t):], 'style': 'pylist', 'kind': 'pylist'}
_BUL = re.compile('(?m)^(?P<ind>[ \\t]*[-*•][ \\t]+)(?P<t>[^\\n]*\\S)[ \\t]*$')

def _bullets(text):
    lines = text.rstrip().split('\n')
    i = len(lines)
    while i > 0 and _BUL.match(lines[i - 1]):
        i -= 1
    n = len(lines) - i
    if not 2 <= n <= 10 or i == 0 or (not lines[i - 1].rstrip().endswith(':')):
        return None
    start = sum((len(x) + 1 for x in lines[:i]))
    spans = []
    pos = start
    for x in lines[i:]:
        m = _BUL.match(x)
        spans.append((pos + m.start('t'), pos + m.end('t'), str(len(spans))))
        pos += len(x) + 1
    opts = [text[s:e] for s, e, _ in spans]
    lead = [text[spans[j - 1][1] if j else start:s] for j, (s, e, _) in enumerate(spans)]
    return {'prefix': text[:start], 'labels': [l for _, _, l in spans], 'lead': lead, 'opts': opts, 'seps': [''] * (len(opts) - 1), 'tail': text[spans[-1][1]:], 'style': 'bullets', 'kind': 'bullets'}

def parse_mc(text):
    best = None
    for run in _line_runs(text):
        s = run[0]
        style = 'line:' + (s.group('op') or '') + 'L' + (s.group('cl') or '') + (s.group('pu') or '').strip()
        cand = (run[-1].start(), 1, [(m.start(), m.end(), m.group('l')) for m in run], 'line', style)
        if best is None or cand[:2] > best[:2]:
            best = cand
    for spans in _inline_runs(text):
        tok = text[spans[0][0]:spans[0][1]].strip()
        cand = (spans[-1][0], 0, spans, 'inline', 'inline:' + re.sub('[A-Ja-j]', 'L', tok, count=1))
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is not None:
        p = _build(text, best[2], best[3], best[4])
        if p is not None:
            return p
    return _json_choices(text) or _pydict(text) or _pylist(text) or _bullets(text)
_ANS = re.compile('^(?P<pre>\\s*(?:(?:the\\s+)?(?:correct\\s+)?(?:answer|option|choice)(?:\\s+is)?\\s*[:\\-]?\\s*)?\\(?)(?P<l>[A-Ja-j])(?P<post>\\)?[.:]?\\s*)$', re.I)
_BOXED = re.compile('^(?P<pre>\\s*\\\\boxed\\{\\s*\\(?)(?P<l>[A-Ja-j])(?P<post>\\)?\\s*\\}\\s*\\.?\\s*)$')
_ANS_TXT = re.compile('^(?P<pre>\\s*\\(?)(?P<l>[A-Ja-j])(?P<post>\\)?\\s*[,.:)\\-]\\s*(?P<txt>.+?)\\s*)$', re.S)
_norm = lambda s: re.sub('[\\W_]+', ' ', s).strip().lower()

def parse_answer(out, labels, opts=None):
    for rx in (_ANS, _BOXED):
        m = rx.match(out)
        if m and m.group('l') in labels:
            return (m.group('pre'), m.group('l'), m.group('post'))
    m = _ANS_TXT.match(out)
    if m and opts is not None and (m.group('l') in labels) and (_norm(m.group('txt')) == _norm(opts[labels.index(m.group('l'))])):
        return (m.group('pre'), m.group('l'), m.group('post'))
    return None
_ARTICLE_NEXT = re.compile('\\s+(?!(?:is|was|are|were|would|could|can|cannot|should|will|might|may|must|seems?|appears?|states?|says?|suggests?|refers?|describes?|correctly|incorrectly|and|or|because|only)\\b)[a-z]')

def _mentions(out, labels, opts, allow_multi=False):
    L = '|'.join(map(re.escape, labels))
    for rx in (_ANS, _BOXED):
        m = rx.match(out)
        if m and m.group('l') in labels:
            return [(m.start('l'), m.end('l'), m.group('l'))]
    found, covered = ([], [])
    m = re.match(f'^\\s*(?:\\*\\*)?(?:(?i:(?:the\\s+)?(?:correct\\s+)?(?:answer|option|choice)(?:\\s+is)?)\\s*[:\\-]?\\s*)?[\\(\\[]?(?P<l>{L})(?:[\\)\\]]\\.?|[.:,)](?=\\s)|[ \\t]+[-–](?=\\s))(?:\\*\\*)?(?=\\s|$)', out)
    if m:
        found.append((m.start('l'), m.end('l'), m.group('l')))
        covered.append((m.start(), m.end()))
        o = opts[labels.index(m.group('l'))].strip()
        rest = out[m.end():]
        if o and rest.lstrip().startswith(o):
            s = m.end() + (len(rest) - len(rest.lstrip()))
            covered.append((s, s + len(o)))
    for i, l in enumerate(labels):
        o = opts[i].strip()
        if len(o) < 2:
            continue
        for x in re.finditer(f'(?<![A-Za-z0-9])(?P<l>{re.escape(l)})[\\)\\].:][ \\t]+{re.escape(o[:60])}', out):
            if not any((a <= x.start() < b for a, b in covered)):
                found.append((x.start('l'), x.end('l'), l))
                covered.append((x.start(), x.end()))
    strict = re.compile(f'[\\(\\[](?P<a>{L})[\\)\\]]|\\\\boxed\\{{\\s*\\(?(?P<b>{L})\\)?\\s*\\}}|\\\\(?:mathrm|text|textbf|mathbf|textit)\\{{\\s*\\(?(?P<e>{L})\\)?\\s*\\}}|(?i:\\b(?:option|choice|answer(?:\\s+is)?|answer\\s*:))\\s*\\**\\s*[\\(\\[]?(?P<c>{L})[\\)\\]]?(?![A-Za-z0-9])|(?m:^[ \\t]*(?P<d>{L})[\\)\\].:](?=\\s))')
    for x in strict.finditer(out):
        g = next((k for k in 'abcde' if x.group(k)))
        if any((a <= x.start(g) < b for a, b in covered)):
            continue
        found.append((x.start(g), x.end(g), x.group(g)))
        covered.append((x.start(), x.end()))
    for x in re.finditer(f"(?<![A-Za-z0-9_\\\\{{'’])(?:{L})(?![A-Za-z0-9_'’])", out):
        if any((a <= x.start() < b for a, b in covered)):
            continue
        if x.group(0) in 'Aa' and _ARTICLE_NEXT.match(out, x.end()):
            continue
        return 'answer-ambiguous'
    found = sorted(set(found))
    if not found:
        return []
    if len({l for _, _, l in found}) > 1:
        if not allow_multi:
            return 'answer-multi-label'
        if re.search(f'(?<![A-Za-z0-9])(?:{L})\\s*(?:-|–|~|to|through)\\s*(?:{L})(?![A-Za-z0-9])', out):
            return 'answer-label-range'
    return sorted(found)

def _render(p, perm):
    n = len(p['labels'])
    if p['kind'] == 'json':
        d = dict(p['obj'])
        d['text'] = [p['opts'][perm[j]] for j in range(n)]
        return p['prefix'] + json.dumps(d) + p['tail']
    if p['kind'] == 'pylist':
        return p['prefix'] + repr([p['opts'][perm[j]] for j in range(n)]) + p['tail']
    if p['kind'] == 'pydict':
        return p['prefix'] + repr({p['labels'][j]: p['opts'][perm[j]] for j in range(n)}) + p['tail']
    parts = [p['prefix']]
    for j in range(n):
        parts.append(p['lead'][j] + p['opts'][perm[j]])
        if j < len(p['seps']):
            parts.append(p['seps'][j])
    parts.append(p['tail'])
    return ''.join(parts)

def _refs(labels):
    L = '|'.join(map(re.escape, labels))
    return re.compile(f'(?<![A-Za-z])(?:{L})\\s*(?:and|or|&|,)\\s*(?:{L})(?![A-Za-z])|\\b(?:[Cc]hoices?|[Oo]ptions?|[Aa]nswers?|[Ss]tatements?)\\s+\\(?(?:{L})(?![A-Za-z])|\\((?:{L})\\)|\\b(?:[Aa]bove|[Bb]elow)\\b|\\b(?:[Aa]ll|[Nn]one|[Bb]oth) of the (?:above|options)\\b')

def _tail_refs(p):
    L = '|'.join(map(re.escape, p['labels']))
    rx = re.compile(f'[\\(\\[](?P<a>{L})[\\)\\]]|(?<![A-Za-z0-9])(?P<b>{L})\\)|(?i:\\b(?:option|choice|answer(?:\\s+is)?|answer\\s*:))\\s*[\\(\\[]?(?P<c>{L})(?![A-Za-z0-9])')
    named = {next((x.group(k) for k in 'abc' if x.group(k))) for x in rx.finditer(p['tail'])}
    return bool(named) and named != set(p['labels'])

def _answer(p, out, allow_multi=False, list_index_base=None):
    if p['kind'] == 'pylist':
        if list_index_base is not None and re.fullmatch('\\s*\\d+\\s*', out):
            i = int(out) - list_index_base
            return ('index', i) if 0 <= i < len(p['opts']) else 'answer-not-a-label'
    if p['kind'] in ('bullets', 'pylist'):
        n = _norm(out)
        return ('text', None) if n and sum((n == _norm(o) for o in p['opts'])) == 1 else 'answer-not-a-label'
    ms = _mentions(out, p['labels'], p['opts'], allow_multi)
    if isinstance(ms, str):
        return ms
    if ms:
        return ('label', ms)
    n = _norm(out)
    if n and sum((n == _norm(o) for o in p['opts'])) == 1:
        return ('text', None)
    return 'answer-not-a-label'

def shuffle_row(text, out, perm, allow_multi=False, list_index_base=None):
    p = parse_mc(text)
    if p is None:
        return 'no-options'
    n = len(p['labels'])
    a = _answer(p, out, allow_multi, list_index_base)
    if isinstance(a, str):
        return a
    if len(perm) != n:
        return 'n-mismatch'
    if len({o.strip().lower() for o in p['opts']}) < n:
        return 'repeated-options'
    if p['kind'] not in ('bullets', 'pylist'):
        rr = _refs(p['labels'])
        if any((rr.search(o) for o in p['opts'])):
            return 'option-refers-to-labels'
        if _tail_refs(p):
            return 'prompt-refers-to-labels'
    new_text = _render(p, perm)
    if a[0] == 'label':
        new_out, last = ([], 0)
        for s, e, l in a[1]:
            new_out += [out[last:s], p['labels'][perm.index(p['labels'].index(l))]]
            last = e
        new_out = ''.join(new_out) + out[last:]
    elif a[0] == 'index':
        m = re.fullmatch('(\\s*)\\d+(\\s*)', out)
        new_out = m.group(1) + str(perm.index(a[1]) + list_index_base) + m.group(2)
    else:
        new_out = out
    q = parse_mc(new_text)
    if q is None or q['kind'] != p['kind'] or q['labels'] != p['labels'] or ([o.strip() for o in q['opts']] != [p['opts'][perm[j]].strip() for j in range(n)]) or (q['prefix'] != p['prefix']) or (q['tail'] != p['tail']):
        return 'self-check'
    b = _answer(q, new_out, allow_multi, list_index_base)
    if isinstance(b, str) or b[0] != a[0]:
        return 'self-check-answer'
    if a[0] == 'index' and q['opts'][b[1]] != p['opts'][a[1]]:
        return 'self-check-answer'
    if a[0] == 'label':
        if len(b[1]) != len(a[1]) or any((q['opts'][q['labels'].index(lb)].strip() != p['opts'][p['labels'].index(la)].strip() for (_, _, la), (_, _, lb) in zip(a[1], b[1]))):
            return 'self-check-answer'
    return (new_text, new_out)
_STRICT_ANS = re.compile('^\\s*(?:(?i:(?:the\\s+)?(?:correct\\s+)?answer(?:\\s+is)?)\\s*:?\\s*)?[\\(\\[]?(?P<l>[A-Ja-j])[\\)\\]]?\\.?\\s*$')
_ALLREF = re.compile('(?i)\\b(?:all|none|both|neither|any)\\s+(?:of\\s+)?(?:the\\s+)?(?:above|these|those|previous|preceding|following|options|choices|answers|statements)\\b|^\\s*(?:none|all|both|neither)\\s*\\.?\\s*$|以上|上述|上記|いずれも|모두|위의|위 보기|上面|都对|都不对|都正确|都不正确|edellä|yllä|tất cả|không có|cả hai|все перечисл|все выше|ни один из|ничего из|усі перелічені|жоден з|hepsi|hiçbiri|alle (?:obigen|genannten)|keine der|todas? las? (?:anteriores|opciones)|ninguna de|toutes? les (?:réponses|propositions)|aucune des|todas as anteriores|nenhuma das|tutte le precedenti|nessuna delle|wszystkie powyższe|żadna z|alle bovenstaande|geen van|جميع ما سبق|لا شيء مما|كل ما سبق|सभी|इनमें से कोई नहीं')

def shuffle_row_strict(text, out, perm):
    p = parse_mc(text)
    if p is None:
        return 'no-options'
    if not str(p.get('style', '')).startswith('line:'):
        return 'strict-not-line-options'
    m = _STRICT_ANS.match(out)
    if not m or m.group('l') not in p['labels']:
        return 'strict-not-bare-label'
    if any((_ALLREF.search(o) for o in p['opts'])):
        return 'strict-option-refers-to-others'
    return shuffle_row(text, out, perm)
