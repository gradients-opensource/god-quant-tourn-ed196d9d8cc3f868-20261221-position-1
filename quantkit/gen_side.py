import argparse
import collections
import json
import os
import random
import time

def question_len(labels) -> int:
    return next((j for j, x in enumerate(labels) if x != -100), len(labels))

def pick_hard(nll, share: float) -> list:
    order = sorted(range(len(nll)), key=lambda i: -nll[i])
    return sorted(order[:max(1, int(share * len(nll)))])

def cut_prompts(rows, idx, rep: int, cut, rng):
    out = []
    for i in idx:
        ids, lab = (rows[i]['input_ids'], rows[i]['labels'])
        k = question_len(lab)
        for _ in range(rep):
            c = max(1, min(k, rng.randint(max(1, int(cut[0] * k)), max(1, int(cut[1] * k)))))
            out.append((ids[:c], max(16, min(2048 - c, 2 * (len(ids) - c) + 64))))
    return out

def enough(gens, src, tokens: int, rng, margin: float=1.15) -> list:
    order = list(range(len(gens)))
    rng.shuffle(order)
    out, n = ([], 0)
    for i in order:
        if n >= margin * tokens:
            break
        out.append(gens[i])
        n += len(src[i]['input_ids'])
    return out

def budget(rows, tokens: int, rng) -> list:
    rows = list(rows)
    rng.shuffle(rows)
    out, n = ([], 0)
    for r in rows:
        if n + len(r['input_ids']) > tokens:
            break
        out.append(r)
        n += len(r['input_ids'])
    return out

def end_tokens(rows, tok_eos) -> list:
    last = collections.Counter((r['labels'][-1] for r in rows if r['labels'] and r['labels'][-1] != -100))
    out = [last.most_common(1)[0][0]] if last else []
    if tok_eos is not None and tok_eos not in out:
        out.append(tok_eos)
    return out

def rows_digest(ids_lists) -> int:
    import array
    import zlib
    c = 0
    for ids in ids_lists:
        c = zlib.crc32(array.array('q', [len(ids), *ids]).tobytes(), c)
    return c

class HidSink:

    def __init__(self, fd: int, rows, cap_bytes: float):
        self.fd, self.rows, self.cap = (fd, rows, cap_bytes)
        self.k, self.buf = (0, None)

    def start(self, hidden: int) -> None:
        import mmap
        import torch
        self.H, self.offs, o = (hidden, [], 0)
        for r in self.rows:
            nb = max(len(r['input_ids']) - 1, 0) * hidden * 2
            if o + nb > self.cap:
                break
            self.offs.append(o)
            o += nb
        self.k, self.bytes = (len(self.offs), o)
        os.ftruncate(self.fd, max(o, 2))
        if os.environ.get('SN56_SINK_FALLOC', '0') == '1' and o > 0:
            import threading
            threading.Thread(target=os.posix_fallocate, args=(self.fd, 0, o), daemon=True).start()
        self.mm = mmap.mmap(self.fd, max(o, 2))
        self.buf = torch.frombuffer(self.mm, dtype=torch.bfloat16)

    def wants(self, grp) -> bool:
        return any((i < self.k for i in grp))

    def put(self, grp, hc) -> None:
        for r, i in enumerate(grp):
            n = len(self.rows[i]['input_ids']) - 1
            if i < self.k and n > 0:
                o = self.offs[i] // 2
                self.buf[o:o + n * self.H].view(n, self.H).copy_(hc[r, :n])

    def put_packed(self, grp, packed, ev=None) -> None:
        t0 = time.time()
        if ev is not None:
            ev.synchronize()
        t1 = time.time()
        o2 = 0
        for i in grp:
            n = len(self.rows[i]['input_ids']) - 1
            if i < self.k and n > 0:
                o = self.offs[i] // 2
                self.buf[o:o + n * self.H].view(n, self.H).copy_(packed[o2:o2 + n])
                o2 += n
        self.t_ev = getattr(self, 't_ev', 0.0) + t1 - t0
        self.t_copy = getattr(self, 't_copy', 0.0) + time.time() - t1

    def finish(self, meta: str, secs: float) -> None:
        m = {'rows': self.k, 'hidden': self.H, 'bytes': self.bytes, 'digest': rows_digest((r['input_ids'] for r in self.rows[:self.k])), 'seconds': round(secs, 1)}
        with open(meta + '.tmp', 'w') as f:
            json.dump(m, f)
        os.replace(meta + '.tmp', meta)

class GenStates:

    def __init__(self, runner, fd_path: str, cap_rows: int, chunk_rows: int=1 << 18, row0: int=0):
        import mmap
        import torch
        self.r = runner
        model = self.r.model
        self.H = model.config.hidden_size if hasattr(model, 'config') else self.r.model_config.get_hidden_size()
        self.dev = self.r.device
        self.cap, self.n, self.flushed = (cap_rows, 0, 0)
        fd = os.open(fd_path, os.O_RDWR)
        end = (row0 + cap_rows) * self.H * 2
        if os.fstat(fd).st_size < end:
            os.ftruncate(fd, end)
        self.mm = mmap.mmap(fd, cap_rows * self.H * 2, offset=row0 * self.H * 2)
        os.close(fd)
        self.host = torch.frombuffer(self.mm, dtype=torch.bfloat16).view(cap_rows, self.H)
        self.chunks = [torch.empty(chunk_rows, self.H, dtype=torch.bfloat16, device=self.dev) for _ in range(2)]
        self.chunk, self.ci = (self.chunks[0], 0)
        self.bounce = torch.empty(chunk_rows, self.H, dtype=torch.bfloat16, pin_memory=True)
        self.side = torch.cuda.Stream(device=self.dev)
        self.ev = [None, None]
        from concurrent.futures import ThreadPoolExecutor
        self.pool, self.fut = (ThreadPoolExecutor(1), None)
        self.idc = {}
        self.pos = torch.empty(cap_rows, dtype=torch.int64, device=self.dev)
        self.req = []
        self.c0 = 0
        self.on = True
        self.ids_seen = None
        if hasattr(self.r, 'execute_model_state'):
            orig = self.r.sample

            def sample(hs, ib, *a, **k):
                if self.on:
                    li = ib.logits_indices
                    self._take(hs[li], ib.positions[li], ib.req_ids)
                return orig(hs, ib, *a, **k)
            self.r.sample = sample
        else:
            orig = model.compute_logits

            def compute_logits(hs, *a, **k):
                if self.on:
                    n = hs.shape[0]
                    qsl = self.r.query_start_loc.gpu[1:n + 1] - 1
                    self._take(hs, self.r.positions[qsl], self.r.input_batch.req_ids[:n])
                return orig(hs, *a, **k)
            model.compute_logits = compute_logits

    def _take(self, hs, pos, ids):
        n = hs.shape[0]
        if n != len(ids) or self.n + n > self.cap:
            self.on = False
            return
        if self.ids_seen is None:
            self.ids_seen = list(ids[:3])
        idc = self.idc
        for x in ids:
            v = idc.get(x)
            if v is None:
                v = idc[x] = int(str(x).split('-')[0])
            self.req.append(v)
        self.pos[self.n:self.n + n].copy_(pos)
        k = self.n - self.flushed
        if k + n > self.chunk.shape[0]:
            self.flush()
            k = 0
        self.chunk[k:k + n].copy_(hs)
        self.n += n

    def flush(self, wait: bool=False):
        import torch
        k = self.n - self.flushed
        if k > 0:
            if self.fut is not None:
                self.fut.result()
            cur = torch.cuda.current_stream(self.dev)
            self.side.wait_stream(cur)
            with torch.cuda.stream(self.side):
                self.bounce[:k].copy_(self.chunk[:k], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.side)
            self.ev[self.ci] = ev
            o = self.flushed

            def drain(ev=ev, o=o, k=k):
                ev.synchronize()
                self.host[o:o + k].copy_(self.bounce[:k])
            self.fut = self.pool.submit(drain)
            self.flushed = self.n
            self.ci ^= 1
            self.chunk = self.chunks[self.ci]
            if self.ev[self.ci] is not None:
                cur.wait_event(self.ev[self.ci])
        if wait and self.fut is not None:
            self.fut.result()

    def finish(self, keys_path: str) -> dict:
        import time as _t
        import numpy as np
        t0 = _t.time()
        self.flush(wait=True)
        self.on = False
        t1 = _t.time()
        pos = self.pos[:self.n].cpu().numpy()
        req = np.asarray(self.req[:self.n], dtype=np.int64)
        np.save(keys_path, req * 4096 + pos)
        return {'n': int(self.n), 'H': int(self.H), 'ids_seen': [str(x) for x in self.ids_seen or []], 'flush_s': round(t1 - t0, 2), 'keys_s': round(_t.time() - t1, 2)}

def _fast_alloc_install(w=None):
    from vllm.v1.core import kv_cache_manager as km
    from vllm.v1.core import single_type_kv_cache_manager as st
    from vllm.v1.request import RequestStatus
    KM = km.KVCacheManager
    if getattr(KM, '_sn56_fast', False):
        return True
    orig = KM.allocate_slots
    plain = tuple((c for c in (getattr(st, 'FullAttentionManager', None), getattr(st, 'SlidingWindowManager', None)) if c is not None))
    running = RequestStatus.RUNNING

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None, num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False, num_encoder_tokens=0, full_sequence_must_fit=False, reserved_blocks=0, has_scheduled_reqs=True):
        if num_new_tokens > 0 and new_computed_blocks is None and (not num_new_computed_tokens) and (not num_lookahead_tokens) and (not num_external_computed_tokens) and (not num_encoder_tokens) and (not full_sequence_must_fit) and (not self.enable_caching) and (request.status == running):
            need = min(request.num_computed_tokens + num_new_tokens, self.max_model_len)
            rid = request.request_id
            for m in self.coordinator.single_type_managers:
                if type(m) not in plain or rid in getattr(m, '_partial_hit_reqs', ()) or len(m.req_to_blocks.get(rid, ())) * m.block_size < need:
                    break
            else:
                return self.empty_kv_cache_blocks
        return orig(self, request, num_new_tokens, num_new_computed_tokens=num_new_computed_tokens, new_computed_blocks=new_computed_blocks, num_lookahead_tokens=num_lookahead_tokens, num_external_computed_tokens=num_external_computed_tokens, delay_cache_blocks=delay_cache_blocks, num_encoder_tokens=num_encoder_tokens, full_sequence_must_fit=full_sequence_must_fit, reserved_blocks=reserved_blocks, has_scheduled_reqs=has_scheduled_reqs)
    KM.allocate_slots = allocate_slots
    KM._sn56_fast = True
    return True

def _gs_install(w, fd_path, cap_rows, row0=0):
    r = getattr(w, 'model_runner', None) or w.worker.model_runner
    w._sn56_gs = GenStates(r, fd_path, cap_rows, row0=row0)
    return int(w._sn56_gs.H)

def _gs_finish(w, keys_path):
    return w._sn56_gs.finish(keys_path)

class GenStatesClient:

    def __init__(self, llms, fd: int, cap_rows: int, keys_path: str):
        self.llms = llms if isinstance(llms, (list, tuple)) else [llms]
        self.keys_path, self.cap = (keys_path, -(-cap_rows // 4096) * 4096)
        self.H = None
        for e, llm in enumerate(self.llms):
            self.H = llm.collective_rpc(_gs_install, args=(f'/proc/{os.getpid()}/fd/{fd}', self.cap, e * self.cap))[0]
        self.n, self.ids_seen = (0, None)

    def index(self, kept) -> tuple:
        import numpy as np
        t0 = time.time()
        keys, rows, metas = ([], [], [])
        for e, llm in enumerate(self.llms):
            kp = f'{self.keys_path}.{e}.npy'
            m = llm.collective_rpc(_gs_finish, args=(kp,))[0]
            metas.append(m)
            keys.append(np.load(kp))
            rows.append(e * self.cap + np.arange(m['n'], dtype=np.int64))
        self.n, self.ids_seen = (sum((m['n'] for m in metas)), metas[0]['ids_seen'])
        t1 = time.time()
        out = gen_index(np.concatenate(keys), kept, np.concatenate(rows))
        print(f"[gen_side] states finish: rpc {t1 - t0:.2f} s (flush {[m.get('flush_s') for m in metas]} s, keys {[m.get('keys_s') for m in metas]} s), index {time.time() - t1:.2f} s", flush=True)
        return out

def gen_index(key, kept, rows=None) -> tuple:
    import numpy as np
    order = np.argsort(key, kind='stable')
    ks = key[order]
    last = np.r_[ks[1:] != ks[:-1], True]
    uk, ur = (ks[last], order[last])
    if rows is not None:
        ur = rows[ur]
    out, found = ([], 0)
    for j, c, L in kept:
        want = j * 4096 + np.arange(c - 1, L - 1)
        at = np.searchsorted(uk, want)
        ok = (at < len(uk)) & (uk[np.minimum(at, len(uk) - 1)] == want)
        if ok.all():
            out.append(ur[at].astype(np.int64).tolist())
            found += 1
        else:
            out.append(None)
    return (out, found)

def nll_vllm(llm, rows):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    outs = llm.generate([TokensPrompt(prompt_token_ids=r['input_ids']) for r in rows], SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
    res = []
    for r, o in zip(rows, outs):
        lp, ids, lab = (o.prompt_logprobs, r['input_ids'], r['labels'])
        v = [-lp[j][ids[j]].logprob for j in range(1, len(ids)) if lab[j] != -100 and lp[j] is not None]
        res.append(sum(v) / max(len(v), 1))
    return res

def load_hf(model_dir, device: str='cuda', attn: str=''):
    import torch
    from transformers import AutoModelForCausalLM
    kw = {'attn_implementation': attn} if attn else {}
    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, **kw).to(device).eval()
_CE = {}

def _ce_fn():
    if 'f' not in _CE:
        import torch

        def ce(h, w, t, cap: float):
            z = torch.nn.functional.linear(h, w).float()
            if cap > 0:
                z = torch.tanh(z / cap) * cap
            return torch.nn.functional.cross_entropy(z, t, reduction='none')
        _CE['f'] = torch.compile(ce, dynamic=True)
    return _CE['f']

def nll_hf(model_dir, rows, max_tokens: int=32768, device: str='cuda', attn: str='', model=None, pad_to: int=0, sink=None, fused: bool=False, sync: bool=False):
    import torch
    m = model if model is not None else load_hf(model_dir, device, attn)
    del model
    if sink is not None:
        sink.start(m.config.hidden_size)
    cap = getattr(m.config, 'final_logit_softcapping', None)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['input_ids']))
    res = [0.0] * len(rows)
    cuda = torch.device(device).type == 'cuda' and (not sync)
    done = []
    pbox = {'fut': None, 'k': 0, 'buf': [None, None]}
    if cuda:
        from concurrent.futures import ThreadPoolExecutor
        pbox.update(side=torch.cuda.Stream(device=device), pool=ThreadPoolExecutor(1))
    with torch.no_grad():
        a = 0
        while a < len(order):
            b = a
            while b < len(order) and (b - a + 1) * len(rows[order[b]]['input_ids']) <= max_tokens:
                b += 1
            b = max(b, a + 1)
            grp = order[a:b]
            L = max((len(rows[i]['input_ids']) for i in grp))
            if pad_to:
                L = -(-L // pad_to) * pad_to
            ids = torch.zeros(len(grp), L, dtype=torch.long)
            lab = torch.full((len(grp), L), -100, dtype=torch.long)
            for r, i in enumerate(grp):
                n = len(rows[i]['input_ids'])
                ids[r, :n] = torch.tensor(rows[i]['input_ids'])
                lab[r, :n] = torch.tensor(rows[i]['labels'])
            if not cuda:
                h = m.model(input_ids=ids.to(device), use_cache=False).last_hidden_state
                if sink is not None and sink.wants(grp):
                    sink.put(grp, h[:, :-1].to('cpu'))
                tgt = lab[:, 1:].to(device)
                sel = tgt != -100
                hs, ts = (h[:, :-1][sel], tgt[sel])
                rows_of = torch.arange(len(grp), device=sel.device)[:, None].expand_as(sel)[sel]
            else:
                fsel = (lab[:, 1:] != -100).reshape(-1).nonzero().squeeze(1)
                idx_h = fsel // (L - 1) * L + fsel % (L - 1)
                ts_h, rows_h = (lab[:, 1:].reshape(-1).index_select(0, fsel), fsel // (L - 1))
                h = m.model(input_ids=ids.pin_memory().to(device, non_blocking=True), use_cache=False).last_hidden_state
                H = h.shape[-1]
                hf = h.view(-1, H)
                if sink is not None and sink.wants(grp):
                    want = [(r, len(rows[i]['input_ids']) - 1) for r, i in enumerate(grp) if i < sink.k and len(rows[i]['input_ids']) > 1]
                    pidx = torch.cat([torch.arange(n) + r * L for r, n in want]) if want else torch.zeros(0, dtype=torch.long)
                    packed = hf.index_select(0, pidx.pin_memory().to(device, non_blocking=True))
                    if pbox['fut'] is not None:
                        t_w = time.time()
                        pbox['fut'].result()
                        sink.t_wait = getattr(sink, 't_wait', 0.0) + time.time() - t_w
                    k = pbox['k'] = pbox['k'] ^ 1
                    if pbox['buf'][k] is None or pbox['buf'][k].shape[0] < packed.shape[0]:
                        pbox['buf'][k] = torch.empty(max(packed.shape[0], max_tokens), H, dtype=h.dtype, pin_memory=True)
                    side = pbox['side']
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        dst = pbox['buf'][k][:packed.shape[0]]
                        dst.copy_(packed, non_blocking=True)
                        packed.record_stream(side)
                        ev = torch.cuda.Event()
                        ev.record(side)
                    pbox['fut'] = pbox['pool'].submit(sink.put_packed, list(grp), dst, ev)
                hs = hf.index_select(0, idx_h.pin_memory().to(device, non_blocking=True))
                ts = ts_h.pin_memory().to(device, non_blocking=True)
                rows_of = rows_h.pin_memory().to(device, non_blocking=True)
            parts = []
            for c0 in range(0, hs.shape[0], 2048):
                if fused and getattr(m.lm_head, 'bias', None) is None:
                    parts.append(_ce_fn()(hs[c0:c0 + 2048], m.lm_head.weight, ts[c0:c0 + 2048], float(cap or 0.0)))
                    continue
                logits = m.lm_head(hs[c0:c0 + 2048]).float()
                if cap:
                    logits = torch.tanh(logits / cap) * cap
                parts.append(torch.nn.functional.cross_entropy(logits, ts[c0:c0 + 2048], reduction='none'))
            tok_nll = torch.cat(parts)
            s = torch.zeros(len(grp), device=tok_nll.device).index_add_(0, rows_of, tok_nll)
            c = torch.zeros(len(grp), device=tok_nll.device).index_add_(0, rows_of, torch.ones_like(tok_nll))
            done.append((grp, s / c.clamp_min(1)))
            a = b
        if pbox['fut'] is not None:
            pbox['fut'].result()
        for grp, v in done:
            for i, x in zip(grp, v.tolist()):
                res[i] = float(x)
    del m
    if device == 'cuda':
        torch.cuda.empty_cache()
    return res

def stream(llm, gens, stop, tokens: int, rng, mark, seconds: float=0.0, js=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    eng = llm.llm_engine
    order = list(range(len(gens))) if js is None else list(js)
    rng.shuffle(order)
    for j in order:
        eng.add_request(str(j), TokensPrompt(prompt_token_ids=gens[j][0]), SamplingParams(temperature=1.0, top_p=1.0, detokenize=False, max_tokens=gens[j][1], stop_token_ids=stop, output_kind=RequestOutputKind.DELTA))
    acc, total, cut, t0, why, dropped = ({}, 0, 0, time.time(), 'the budget', False)
    fin, used, room, run = (0, 0, 0, {})
    proj_min = int(os.environ.get('SN56_GEN_PROJ_MIN', '64'))
    while eng.has_unfinished_requests():
        for o in eng.step():
            j = int(o.request_id)
            if j not in acc:
                acc[j] = []
                total += len(gens[j][0])
                run[j] = True
            t = o.outputs[0].token_ids if o.outputs else []
            acc[j].extend(t)
            total += len(t)
            if o.finished:
                run.pop(j, None)
                fin, used, room = (fin + 1, used + len(acc[j]), room + gens[j][1])
        if not dropped and fin >= proj_min and (proj_min > 0):
            share = used / max(room, 1)
            ahead = sum((gens[j][1] - len(acc[j]) for j in run)) * share
            if total + ahead >= tokens:
                eng.abort_request([str(j) for j in order if j not in acc])
                dropped = True
                mark(f'stream: admission closed at {total} tokens + {ahead:.0f} expected from {len(run)} running (share {share:.2f})')
        if seconds > 0 and time.time() - t0 > seconds and (total < tokens):
            why = f'the {seconds:g} s cap ({total} tokens)'
        if why != 'the budget':
            left = [str(j) for j in order if j not in acc or (len(acc[j]) < gens[j][1] and (not acc[j] or acc[j][-1] not in stop))]
            cut = sum((1 for j in left if int(j) in acc))
            eng.abort_request(left)
            break
        if total >= tokens and (not dropped):
            eng.abort_request([str(j) for j in order if j not in acc])
            dropped = True
    mark(f"stream{('' if js is None else f' ({len(order)} of {len(gens)})')}: {len(acc)} generations started, {cut} cut at {why}")
    rows = [{'input_ids': gens[j][0] + g, 'labels': [-100] * len(gens[j][0]) + g, 'j': j} for j, g in sorted(acc.items()) if len(g) >= 4]
    return (rows, sum((len(g) for g in acc.values())))

def make_llm(a):
    from vllm import LLM
    kw = {'quantization': 'fp8'} if a.quant == 'fp8' else {}
    if getattr(a, 'comp', ''):
        alias = {'none': '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}', 'nonepw': '{"mode": 0}'}
        kw['compilation_config'] = json.loads(alias.get(a.comp, a.comp))
    mem = a.mem
    if a.kv_gb > 0:
        import glob
        try:
            import pynvml
            pynvml.nvmlInit()
            dev = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
            total = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(int(dev) if dev.isdigit() else 0)).total
            weights = sum((os.path.getsize(f) for f in glob.glob(os.path.join(a.model, '*.safetensors'))))
            need = (weights + a.kv_gb * 2 ** 30 + 6 * 2 ** 30) / total
            if need < mem:
                print(f"[gen_side] gpu_memory_utilization {mem} -> {need:.3f} (weights {weights / 2 ** 30:.1f} + KV {a.kv_gb} + 6 GiB of {total / 2 ** 30:.1f}: vLLM's start gate only)", flush=True)
                mem = need
        except Exception as e:
            print(f'[gen_side] start-gate sizing skipped: {e}', flush=True)
    return LLM(model=a.model, dtype='bfloat16', gpu_memory_utilization=mem, max_model_len=2048, seed=a.seed, enable_prefix_caching=False, max_num_seqs=a.max_seqs, max_num_batched_tokens=8192, kv_cache_memory_bytes=int(a.kv_gb * 2 ** 30), kv_cache_dtype=a.kv_dtype, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mem', type=float, default=0.2)
    ap.add_argument('--hard', type=float, default=0.3)
    ap.add_argument('--rep', type=int, default=2)
    ap.add_argument('--cut', default='0.3,0.7')
    ap.add_argument('--tokens', type=int, default=3200000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--nll', default='hf')
    ap.add_argument('--kv-gb', type=float, default=8.0)
    ap.add_argument('--nll-frac', type=float, default=1.0)
    ap.add_argument('--nll-ans', type=int, default=0)
    ap.add_argument('--nll-attn', default='')
    ap.add_argument('--stream', type=int, default=1)
    ap.add_argument('--nll-overlap', type=int, default=0)
    ap.add_argument('--wait-rows', type=float, default=0)
    ap.add_argument('--seconds', type=float, default=0)
    ap.add_argument('--quant', default='none')
    ap.add_argument('--kv-dtype', default='auto')
    ap.add_argument('--max-seqs', type=int, default=512)
    ap.add_argument('--hid-fd', type=int, default=-1)
    ap.add_argument('--hid-gb', type=float, default=0.0)
    ap.add_argument('--hard-from', default='')
    ap.add_argument('--gen-fd', type=int, default=-1)
    ap.add_argument('--wait-hard', type=float, default=900)
    ap.add_argument('--comp', default='')
    ap.add_argument('--engines', type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    try:
        import ctypes
        import signal
        _libc = ctypes.CDLL('libc.so.6')
        _fork = {}

        def _before():
            _fork['parent'] = os.getpid()

        def _die_with_parent():
            _libc.prctl(1, signal.SIGKILL)
            if os.getppid() != _fork.get('parent', os.getppid()):
                os._exit(1)
        os.register_at_fork(before=_before, after_in_child=_die_with_parent)
    except Exception:
        pass
    stats = {'pid': os.getpid()}

    def mark(k):
        stats[k] = round(time.time() - t0, 1)
        print(f"[gen_side {time.strftime('%H:%M:%S')}] {k} at {stats[k]} s", flush=True)
    os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
    if os.environ.get('SN56_GEN_INPROC') == '1':
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    if a.gen_fd >= 0:
        os.environ.setdefault('VLLM_ALLOW_INSECURE_SERIALIZATION', '1')
    if a.hard_from:
        a.nll = 'trainer'
    pre = None
    if a.wait_rows > 0 and a.nll != 'trainer':
        if a.nll == 'hf':
            pre = load_hf(a.model, attn=a.nll_attn)
            mark('nll model loaded')
        t_w = time.time()
        while not os.path.exists(a.rows):
            if time.time() - t_w > a.wait_rows:
                raise RuntimeError(f'no rows at {a.rows} after {a.wait_rows} s')
            time.sleep(0.2)
    early = None
    K = max(1, a.engines)
    if K > 1:
        a.kv_gb, a.max_seqs, a.mem = (a.kv_gb / K, max(1, a.max_seqs // K), a.mem / K)
    if a.nll == 'trainer':
        early = [make_llm(a) for _ in range(K)]
        mark('vllm loaded' + (f' ({K} engines)' if K > 1 else ''))
        t_w = time.time()
        while not os.path.exists(a.rows):
            if time.time() - t_w > a.wait_hard:
                raise RuntimeError(f'no rows at {a.rows} after {a.wait_hard} s')
            time.sleep(0.1)
    rows = [json.loads(l) for l in open(a.rows)]
    mark('rows read')
    rng0 = random.Random(a.seed + 1)
    sub = sorted(rng0.sample(range(len(rows)), max(1, int(a.nll_frac * len(rows))))) if a.nll_frac < 1 else list(range(len(rows)))

    def head(r):
        if a.nll_ans <= 0:
            return r
        n = question_len(r['labels']) + a.nll_ans
        return {'input_ids': r['input_ids'][:n], 'labels': r['labels'][:n]}
    box = {'pre': pre}
    del pre
    sink = HidSink(a.hid_fd, rows, a.hid_gb * 2 ** 30) if a.hid_fd >= 0 and a.hid_gb > 0 and (a.nll_frac >= 1) and (a.nll_ans <= 0) else None

    def nll_job():
        try:
            t_n = time.time()
            box['nll'] = nll_hf(a.model, [head(rows[i]) for i in sub], attn=a.nll_attn, model=box.pop('pre', None), sink=sink)
            mark(f'nll (hf, {len(sub)} rows)')
            if sink is not None:
                sink.finish(a.out + '.hid.json', time.time() - t_n)
                stats.update(hid_rows=sink.k, hid_gb=round(sink.bytes / 2 ** 30, 2))
                mark(f'teacher states of {sink.k} rows for the trainer ({sink.bytes / 2 ** 30:.1f} GB)')
        except BaseException as ex:
            box['err'] = ex
    th = None
    if a.nll == 'trainer':
        t_w = time.time()
        while not os.path.exists(a.hard_from):
            if time.time() - t_w > a.wait_hard:
                raise RuntimeError(f'no hard rows at {a.hard_from} after {a.wait_hard} s')
            time.sleep(0.05)
        hard_idx = json.load(open(a.hard_from))['idx']
        mark(f'hard rows from the trainer ({len(hard_idx)})')
    elif a.nll == 'hf' and a.nll_overlap:
        import threading
        th = threading.Thread(target=nll_job, daemon=True)
        th.start()
    elif a.nll == 'hf':
        nll_job()
        if 'err' in box:
            raise box['err']
        nll_sub = box['nll']
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    if early is not None:
        llms = early
    else:
        llms = [make_llm(a) for _ in range(K)]
        mark('vllm loaded' + (f' ({K} engines)' if K > 1 else ''))
    llm = llms[0]
    if os.environ.get('SN56_GEN_FASTALLOC', '0') == '1':
        os.environ.setdefault('VLLM_ALLOW_INSECURE_SERIALIZATION', '1')
        for e_ in llms:
            e_.collective_rpc(_fast_alloc_install)
        mark('vLLM allocate_slots fast path on')
    gst = None
    if a.gen_fd >= 0:
        try:
            gst = GenStatesClient(llms, a.gen_fd, int(a.tokens * 2 / K) + 65536, a.out + '.keys')
        except Exception as ex:
            print(f'[gen_side] no generated-position states ({type(ex).__name__}: {ex})', flush=True)
    if th is not None:
        th.join()
        if 'err' in box:
            raise box['err']
        nll_sub = box['nll']
    if a.nll == 'vllm':
        nll_sub = nll_vllm(llm, [head(rows[i]) for i in sub])
        mark(f'nll (vllm, {len(sub)} rows)')
    rng = random.Random(a.seed)
    if a.nll == 'trainer':
        idx = sorted(hard_idx)
    elif a.nll == 'none':
        idx = sorted(rng0.sample(range(len(rows)), max(1, int(a.hard * len(rows)))))
    else:
        idx = sorted((sub[j] for j in pick_hard(nll_sub, a.hard)))
    rep, src = (a.rep, sum((len(rows[i]['input_ids']) for i in idx)))
    while rep < 8 and rep * src < 1.15 * a.tokens:
        rep += 1
    stats['rep'] = rep
    gens = cut_prompts(rows, idx, rep, tuple((float(x) for x in a.cut.split(','))), rng)
    src = [rows[i] for i in idx for _ in range(rep)]
    stop = end_tokens(rows, llm.get_tokenizer().eos_token_id)
    new, pos, waves, done_src, done_got, n_new = ([], 0, 0, 0, 0, 0)
    order = list(range(len(gens)))
    if a.stream:
        try:
            if K == 1:
                new, n_new = stream(llm, gens, stop, a.tokens, random.Random(a.seed + 2), mark, a.seconds)
            else:
                import threading
                part = list(range(len(gens)))
                random.Random(a.seed + 3).shuffle(part)
                res = [None] * K

                def run(e):
                    try:
                        res[e] = stream(llms[e], gens, stop, a.tokens // K, random.Random(a.seed + 2 + e), mark, a.seconds, js=part[e::K])
                    except BaseException as ex:
                        res[e] = ex
                ths = [threading.Thread(target=run, args=(e,), daemon=True) for e in range(K)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join()
                for r in res:
                    if isinstance(r, BaseException):
                        raise r
                new = sorted((row for r in res for row in r[0]), key=lambda row: row['j'])
                n_new = sum((r[1] for r in res))
            pos = len(order)
        except Exception as ex:
            print(f'[gen_side] stream failed ({type(ex).__name__}: {ex}); waves instead', flush=True)
            new, n_new = ([], 0)
            try:
                llm.llm_engine.abort_request([str(j) for j in order])
            except Exception:
                pass
    rng.shuffle(order)
    while pos < len(order) and sum((len(r['input_ids']) for r in new)) < a.tokens:
        need = a.tokens - sum((len(r['input_ids']) for r in new))
        goal = 0.3 * need if waves == 0 else 1.05 * need * done_src / max(done_got, 1)
        chunk, s_ = ([], 0)
        while pos < len(order) and (s_ < goal or not chunk):
            chunk.append(order[pos])
            s_ += len(src[order[pos]]['input_ids'])
            pos += 1
        outs = llm.generate([TokensPrompt(prompt_token_ids=gens[j][0]) for j in chunk], [SamplingParams(temperature=1.0, top_p=1.0, detokenize=False, max_tokens=gens[j][1], stop_token_ids=stop) for j in chunk], use_tqdm=False)
        got = 0
        for j, o in zip(chunk, outs):
            g = list(o.outputs[0].token_ids)
            n_new += len(g)
            if len(g) >= 4:
                new.append({'input_ids': gens[j][0] + g, 'labels': [-100] * len(gens[j][0]) + g})
                got += len(new[-1]['input_ids'])
        done_src, done_got, waves = (done_src + s_, done_got + got, waves + 1)
        mark(f'wave {waves}: {len(chunk)} generations, {got} tokens')
    mark('generation done')
    keep = budget(new, a.tokens, rng)
    for r in keep:
        if 'j' in r:
            r['src'], r['cut'] = (idx[r['j'] // rep], len(gens[r['j']][0]))
    if gst is not None:
        if all(('j' in r for r in keep)):
            ix, found = gst.index([(r['j'], r['cut'], len(r['input_ids'])) for r in keep])
            flat, start = ([], [])
            for x in ix:
                start.append(-1 if x is None else len(flat))
                flat.extend(x or [])
            import numpy as np
            np.save(a.out + '.gidx.npy', np.asarray(flat, dtype=np.int64))
            with open(a.out + '.gen.json.tmp', 'w') as f:
                json.dump({'rows': len(keep), 'hidden': gst.H, 'staging_rows': gst.n, 'start': start, 'found': found, 'req_ids_seen': [str(x) for x in gst.ids_seen or []]}, f)
            os.replace(a.out + '.gen.json.tmp', a.out + '.gen.json')
            stats.update(gen_states_rows=found, gen_staging_rows=gst.n)
            mark(f'generated-position states: {found} of {len(keep)} rows complete ({gst.n} staging rows)')
        else:
            print('[gen_side] generated-position states need the stream (request ids): not written', flush=True)
    with open(a.out + '.tmp', 'w') as f:
        for r in keep:
            f.write(json.dumps(r) + '\n')
    os.replace(a.out + '.tmp', a.out)
    stats.update(rows=len(rows), hard=len(idx), generated=len(new), kept=len(keep), tokens=sum((len(r['input_ids']) for r in keep)), new_tokens=n_new, waves=waves, stop=stop)
    mark('written')
    json.dump(stats, open(a.out + '.json', 'w'))
    print('GEN_SIDE ' + json.dumps(stats), flush=True)
if __name__ == '__main__':
    main()
