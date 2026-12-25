import json
import math
import os
import shutil
import threading
import time
from pathlib import Path
import torch
_PATH_KEYS = ('SN56_SEP_WORK', 'SN56_CACHE_ROOT', 'SN56_CHECKPOINTS_ROOT', 'SN56_OUTPUT_DIR')
U_BLOCK = 128

def _env(k, d=''):
    return os.environ.get(k, d)

def _cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)((_cpu(v) for v in x))
    return x

def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    torch.save(obj, str(tmp))
    os.replace(tmp, path)

def _load(path) -> dict:
    return torch.load(str(path), map_location='cpu', weights_only=False)

def dir_bytes(d: Path) -> int:
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n

def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)

def train_state(step, seen, computed, elapsed, frac, rng, epoch, opt, masters, rest, scales, dev, neg_gen, cache, seconds, max_steps) -> dict:
    return dict(step=int(step), seen=int(seen), computed=int(computed), elapsed=float(elapsed), frac=float(frac), rng=rng.getstate(), epoch=[list(b) for b in epoch], opt=_cpu(opt.state_dict()), masters=[_cpu(m) for m in masters], rest=[_cpu(p) for p in rest], scales=[_cpu(s) for s in scales], torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None, neg_gen=neg_gen.get_state() if neg_gen is not None else None, cache_log=None if cache is None or getattr(cache, 'log', None) is None else [list(x) for x in cache.log], cache_room=None if cache is None else float(cache.room), seconds=float(seconds), max_steps=int(max_steps))

def _mom(q):
    if q.mom is not None:
        return q.mom
    g = q._wbuf.grad if getattr(q, '_wbuf', None) is not None else None
    return g if g is not None else torch.zeros(q.out_features, q.in_features, dtype=torch.bfloat16)

def latent_state(lat_q, lat_opt) -> dict:
    return dict(names=[(q.out_features, q.in_features) for q in lat_q], u=[_cpu(q.u) for q in lat_q], mom=[_cpu(_mom(q)) for q in lat_q], tau=[float(getattr(q, 'lat_tau', 0.0)) for q in lat_q], n=int(lat_opt.n), updates=int(lat_opt.updates))

@torch.no_grad()
def restore_latent(ls: dict, lat_q, lat_opt) -> None:
    if [tuple(x) for x in ls['names']] != [(q.out_features, q.in_features) for q in lat_q]:
        raise RuntimeError("the saved latent codes do not match this run's latent matrices")
    for q, u, m, t in zip(lat_q, ls['u'], ls['mom'], ls['tau']):
        q.u.copy_(u.to(q.u.device))
        q.mom = m.to(q.u.device, torch.bfloat16).contiguous()
        q.lat_tau = t
        q._wbuf = None
    lat_opt.n, lat_opt.updates = (ls['n'], ls['updates'])

def replay_cache(rs: dict, cache, examples, teacher, prompts: bool, dev, collate, positions, hidden) -> tuple:
    plog = rs.get('cache_log')
    if not plog or cache is None or teacher is None:
        return (0, 0.0)
    t0 = time.time()
    with torch.no_grad():
        for idx in plog:
            ids, _, att = collate(examples, idx, dev)
            fa, _, counts = positions(examples, idx, prompts, dev)
            cache.put(idx, counts, hidden(teacher, ids, att, fa))
    cache.flush()
    if rs.get('cache_room') is not None and abs(cache.room - rs['cache_room']) > 0.5:
        print(f"[ab_ckpt] teacher cache room after the replay {cache.room:.0f} vs saved {rs['cache_room']:.0f} (another cache size)", flush=True)
    return (len(plog), time.time() - t0)

@torch.no_grad()
def restore_train(rs: dict, rng, opt, masters, rest, scales, dev, neg_gen, pair, rank) -> tuple:
    if len(rs['scales']) != len(scales) or any((tuple(a.shape) != tuple(b.shape) for a, b in zip(rs['scales'], scales))):
        raise RuntimeError("the saved multipliers do not match this model's step-wrapped layers")
    if len(rs['masters']) != len(masters):
        raise RuntimeError('the saved train state has another set of trained parameters')
    rng.setstate(rs['rng'])
    opt.load_state_dict(rs['opt'])
    for m, v in zip(masters, rs['masters']):
        m.copy_(v.to(m.device))
    for p, v in zip(rest, rs['rest']):
        p.data.copy_(v.to(p.device))
    for s, v in zip(scales, rs['scales']):
        s.copy_(v.to(s.device))
    torch.set_rng_state(rs['torch_rng'])
    if dev.type == 'cuda' and rs.get('cuda_rng') is not None:
        torch.cuda.set_rng_state(rs['cuda_rng'], dev)
    if neg_gen is not None and rs.get('neg_gen') is not None:
        neg_gen.set_state(rs['neg_gen'])
    if pair is not None and getattr(pair, 'lag', False):
        if rank == 0:
            pair._prev = rs['frac']
        else:
            pair.calls = 1
            pair._pin[1].fill_(rs['frac'])
    return (rs['step'], rs['seen'], rs['computed'], [list(b) for b in rs['epoch']])

def pack_upper(U: torch.Tensor, blk: int=U_BLOCK) -> dict:
    n = U.shape[0]
    Uc = U.detach().cpu()
    parts = []
    for r0 in range(0, n, blk):
        r1 = min(n, r0 + blk)
        lo = Uc[r0:r1, :r0]
        tri = Uc[r0:r1, r0:r1].tril(-1)
        if (lo != 0).any() or torch.signbit(lo).any() or (tri != 0).any() or torch.signbit(tri).any():
            return dict(full=Uc.clone())
        parts.append(Uc[r0:r1, r0:].reshape(-1))
    return dict(n=n, blk=blk, flat=torch.cat(parts) if parts else torch.zeros(0, dtype=Uc.dtype))

def unpack_upper(d: dict, device) -> torch.Tensor:
    if 'full' in d:
        return d['full'].to(device)
    n, blk, flat = (d['n'], d['blk'], d['flat'])
    U = torch.zeros(n, n, dtype=flat.dtype)
    off = 0
    for r0 in range(0, n, blk):
        r1 = min(n, r0 + blk)
        cnt = (r1 - r0) * (n - r0)
        U[r0:r1, r0:] = flat[off:off + cnt].view(r1 - r0, n - r0)
        off += cnt
    return U.to(device)

def _dev_like(saved: str, fallback):
    d = torch.device(saved)
    if d.type == 'cuda' and (not torch.cuda.is_available() or (d.index or 0) >= torch.cuda.device_count()):
        return fallback
    return d

def parse_minutes(s: str) -> float:
    s = s.strip().lower()
    if s.endswith('min'):
        return float(s[:-3])
    if s.endswith('m'):
        return float(s[:-1])
    if s.endswith('s'):
        return float(s[:-1]) / 60.0
    return float(s)

def read_index(d) -> dict:
    f = Path(d) / 'index.json'
    if not f.exists():
        return {}
    return json.loads(f.read_text())

def resolve(spec: str, rdir: str | None) -> tuple:
    spec = spec.strip()
    if spec in ('after_stats', 'after_r2'):
        if not rdir:
            raise ValueError('SN56_AB_RESUME_FROM needs SN56_AB_RESUME_DIR (or SN56_AB_SAVE_DIR)')
        return (spec, Path(rdir), None)
    p = Path(spec)
    if p.is_file():
        return ('r3', p.resolve().parent.parent, p.resolve())
    if spec == 'r3_start' or spec.startswith('r3_snapshot') or spec.startswith('r3@'):
        if not rdir:
            raise ValueError('SN56_AB_RESUME_FROM needs SN56_AB_RESUME_DIR (or SN56_AB_SAVE_DIR)')
        at = 0.0 if spec == 'r3_start' else parse_minutes(spec.split('@', 1)[1]) if '@' in spec else math.inf
        snaps = complete_snapshots(rdir)
        if not snaps:
            raise FileNotFoundError(f'{rdir}: no R3 snapshot')
        ok = [s for s in snaps if s['r3_s'] <= at * 60.0 + 1.0]
        if not ok:
            raise FileNotFoundError(f"{rdir}: no R3 snapshot at or before R3 minute {at:g} (first at {snaps[0]['r3_s'] / 60:.2f})")
        pick = max(ok, key=lambda s: (s['r3_s'], s['tot_step']))
        return ('r3', Path(rdir), Path(rdir) / pick['file'])
    raise ValueError(f'SN56_AB_RESUME_FROM={spec!r}: after_stats, after_r2, r3_start, r3_snapshot[@minutes] or a snapshot file')

def complete_snapshots(d) -> list:
    out = []
    for s in read_index(d).get('snapshots', []):
        if not (Path(d) / s['file']).exists():
            continue
        if s.get('rank1') and (not (Path(d) / s['rank1']).exists()):
            continue
        out.append(s)
    return sorted(out, key=lambda s: (s['r3_s'], s['tot_step']))

class Stages:

    def __init__(self, save_dir, resume_spec, resume_dir, log):
        self.log = log
        self.save = Path(save_dir) if save_dir else None
        self.kind, self.rdir, self.snap_path = (None, None, None)
        if resume_spec:
            self.kind, self.rdir, self.snap_path = resolve(resume_spec, resume_dir or save_dir)
            if not (self.rdir / 'index.json').exists():
                raise FileNotFoundError(f'{self.rdir}: no index.json (not a stage store)')
            if self.save is not None and self.save.resolve() == self.rdir.resolve():
                raise ValueError('SN56_AB_SAVE_DIR must differ from the store a run resumes from')
        self.snap_every = float(_env('SN56_AB_SNAP_EVERY', '300'))
        self.snap_steps = int(_env('SN56_AB_SNAP_STEPS', '0'))
        self.snap_next = self.snap_every
        self.retry = False
        self.max_bytes = float(_env('SN56_AB_SAVE_MAX_GB', '25')) * 2 ** 30
        self.lock = threading.Lock()
        self.r3 = None
        if self.save is not None:
            self.save.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, log):
        sd, rf = (_env('SN56_AB_SAVE_DIR'), _env('SN56_AB_RESUME_FROM'))
        if not sd and (not rf):
            return None
        return cls(sd or None, rf or None, _env('SN56_AB_RESUME_DIR') or None, log)
    saving = property(lambda self: self.save is not None)

    def resumes(self, *kinds) -> bool:
        return self.kind is not None and self.kind in kinds

    def _index_update(self, fn) -> None:
        with self.lock:
            idx = read_index(self.save)
            fn(idx)
            tmp = self.save / f'index.json.tmp{os.getpid()}'
            tmp.write_text(json.dumps(idx, indent=1, default=float))
            os.replace(tmp, self.save / 'index.json')

    def source(self, task, examples, seed: int) -> None:
        from hashlib import sha256
        md = Path(task.model_dir)
        h = sha256((md / 'config.json').read_bytes())
        for f in sorted(md.glob('*.safetensors')):
            h.update(f'{f.name}:{f.stat().st_size}'.encode())
        cal = Path(task.calibration_path) if task.calibration_path else None
        src = dict(model=h.hexdigest()[:16], rows=len(examples), tokens=sum((len(e[0]) for e in examples)), seed=int(seed), first=sha256(json.dumps([list(e[0]) for e in examples[:16]]).encode()).hexdigest()[:16], calibration=cal.stat().st_size if cal and cal.exists() else None, env={k: v for k, v in sorted(os.environ.items()) if k.startswith(('SEP_', 'SN56_', 'V_')) and (not k.startswith('SN56_AB_')) and (k not in _PATH_KEYS)})
        if self.kind is not None:
            old = read_index(self.rdir).get('source', {})
            bad = [k for k in ('model', 'rows', 'tokens', 'seed', 'first', 'calibration') if old.get(k) != src[k]]
            if bad:
                raise RuntimeError(f"resume from {self.rdir}: the saved run had other inputs ({', '.join((f'{k} {old.get(k)} vs {src[k]}' for k in bad))}); same model, data and SN56_SEED needed")
            diff = sorted((k for k in set(old.get('env', {})) | set(src['env']) if old.get('env', {}).get(k) != src['env'].get(k)))
            self.log(f"ab resume from {self.rdir} ({self.kind}{(', ' + self.snap_path.name if self.snap_path else '')}); env differs from the saved run in: " + (', '.join((f"{k}={src['env'].get(k, '<unset>')} (was {old.get('env', {}).get(k, '<unset>')})" for k in diff)) or 'nothing'))
        if self.saving:
            self._index_update(lambda idx: idx.update(source=src, created=idx.get('created', time.time())))

    def save_stats(self, groups, G, x_head, g_tok, left: float) -> float:
        t0 = time.time()
        sd = self.save / 'stats'
        if self.kind is not None and (self.rdir / 'stats' / 'meta.pt').exists():
            sd.mkdir(parents=True, exist_ok=True)
            for f in (self.rdir / 'stats').iterdir():
                link_or_copy(f, sd / f.name)
        else:
            shutil.rmtree(sd, ignore_errors=True)
            sd.mkdir(parents=True)
            gm = {}
            for k, (own, g) in enumerate(groups.items()):
                fn = f'U_{k:04d}.pt'
                pk = pack_upper(g.U)
                _atomic_save(dict(U=pk, X=g.X.detach().cpu().clone()), sd / fn)
                gm[own] = dict(names=list(g.names), rows=list(g.rows), tokens=g.tokens, udev=str(g.U.device), xdev=str(g.X.device), file=fn, packed='full' not in pk)
                del pk
            _atomic_save(dict(groups=gm, G={n: v.detach().cpu().clone() for n, v in G.items()}, gdev={n: str(v.device) for n, v in G.items()}, x_head=None if x_head is None else x_head.detach().cpu().clone(), xdev=None if x_head is None else str(x_head.device), tokens=g_tok), sd / 'meta.pt')
        nb = dir_bytes(sd)
        self._index_update(lambda idx: idx.setdefault('stages', {}).update(after_stats=dict(left_s=left, bytes=nb, t=time.time())))
        self.log(f'ab stage after_stats saved: {nb / 2 ** 30:.2f} GiB in {time.time() - t0:.0f} s ({sd})')
        return time.time() - t0

    def load_stats(self, udev, dev):
        from quantkit_r3 import sep
        t0 = time.time()
        sd = self.rdir / 'stats'
        m = _load(sd / 'meta.pt')
        groups = {}
        for own, gm in m['groups'].items():
            d = _load(sd / gm['file'])
            groups[own] = sep.Group(gm['names'], gm['rows'], unpack_upper(d['U'], udev), d['X'].to(udev), gm['tokens'])
            del d
        G = {n: v.to(_dev_like(m['gdev'][n], dev)) for n, v in m['G'].items()}
        xh = None if m['x_head'] is None else m['x_head'].to(_dev_like(m['xdev'], dev))
        self.log(f'ab stage after_stats loaded from {sd} in {time.time() - t0:.0f} s ({len(groups)} groups)')
        return (groups, G, xh, m['tokens'])

    def stage_left(self, name: str) -> float:
        return float(read_index(self.rdir)['stages'][name]['left_s'])

    def keep_payload(self, path: Path, label: str, gen: int, meta: dict) -> None:
        try:
            if label == 'R2':
                dst = self.save / 'r2.qkf'
            else:
                if _env('SN56_AB_SAVE_PUBLISHED', '1') != '1':
                    return
                sz = path.stat().st_size
                if dir_bytes(self.save) + sz > self.max_bytes:
                    self.log(f'ab: published payload {label} not saved: the store would pass {self.max_bytes / 2 ** 30:.0f} GiB')
                    return
                dst = self.save / f'pub_{gen}.qkf'
            link_or_copy(path, dst)
            self._index_update(lambda idx: idx.setdefault('payloads', {}).update({str(gen): dict(file=dst.name, label=label, meta=meta)}))
        except Exception as e:
            self.log(f'ab: payload {label} not saved ({type(e).__name__}: {e})')

    def save_r2(self, state: dict, left: float) -> float:
        t0 = time.time()
        _atomic_save(dict(state, left=left), self.save / 'r2.pt')
        self._index_update(lambda idx: idx.setdefault('stages', {}).update(after_r2=dict(left_s=left, t=time.time())))
        self.log(f'ab stage after_r2 saved ({time.time() - t0:.1f} s)')
        return time.time() - t0

    def inherit_r2(self) -> None:
        for f in ('r2.pt', 'r2.qkf', 'ab_searches.json'):
            if (self.rdir / f).exists():
                link_or_copy(self.rdir / f, self.save / f)
        src = read_index(self.rdir)

        def upd(idx):
            if 'after_r2' in src.get('stages', {}):
                idx.setdefault('stages', {})['after_r2'] = src['stages']['after_r2']
            for g, pm in src.get('payloads', {}).items():
                if pm['label'] == 'R2':
                    idx.setdefault('payloads', {})[g] = pm
        self._index_update(upd)

    def load_r2(self) -> dict:
        return _load(self.rdir / 'r2.pt')

    def republish(self, gen: int, publish_payload, keep_dir: str, log) -> bool:
        pm = read_index(self.rdir).get('payloads', {}).get(str(gen))
        if pm is None or not (self.rdir / pm['file']).exists():
            return False
        src = self.rdir / pm['file']
        if keep_dir:
            from quantkit_r3.sep_freeform import ab_keep
            ab_keep(keep_dir, src, dict(pm['meta'], resumed=True))
        tmp = Path(_env('SN56_SEP_WORK', '/tmp')) / f'ab_resume_{gen}' / 'payload-0000.qkf'
        link_or_copy(src, tmp)
        publish_payload(tmp)
        shutil.rmtree(tmp.parent, ignore_errors=True)
        log(f"ab: re-published the saved {pm['label']} payload (gen {gen}, {src.stat().st_size} B)")
        return True

    def due(self, r3_s: float, tot_step: int) -> bool:
        if self.retry:
            return True
        if self.snap_steps > 0:
            return tot_step % self.snap_steps == 0
        if self.snap_every > 0 and r3_s >= self.snap_next:
            while self.snap_next <= r3_s:
                self.snap_next += self.snap_every
            return True
        return False

    def save_snapshot(self, meta: dict, tstate: dict) -> Path:
        self.retry = False
        name = f"r3/snap_p{meta['phase']}_s{meta['tot_step']:07d}.pt"
        r1 = rank1_name(meta['phase'], tstate['step']) if meta.get('ddp') else None
        _atomic_save(dict(meta=meta, train=tstate), self.save / name)
        ent = dict(file=name, rank1=r1, phase=meta['phase'], step=tstate['step'], tot_step=meta['tot_step'], r3_s=meta['el_r3'], left_s=meta['left'], a3=meta['a3'], ddp=bool(meta.get('ddp')), t=time.time())
        self._index_update(lambda idx: idx.setdefault('snapshots', []).append(ent))
        self.log(f"ab R3 snapshot {name}: R3 {meta['el_r3'] / 60:.2f} min, step {tstate['step']} (phase {meta['phase']}), {meta['left']:.0f} s of live time left")
        return self.save / name

    def load_snapshot(self) -> tuple:
        d = _load(self.snap_path)
        self.r3 = (d['meta'], d['train'])
        return self.r3

    def rank1_path(self) -> Path | None:
        meta, tst = self.r3
        if not meta.get('ddp'):
            return None
        return self.rdir / rank1_name(meta['phase'], tst['step'])

def rank1_name(phase: int, step: int) -> str:
    return f'r3/rank1_p{int(phase)}_s{int(step):07d}.pt'

def save_rank1(save_dir: str, tstate: dict, log, phase: int=0) -> None:
    p = Path(save_dir) / rank1_name(phase, tstate['step'])
    _atomic_save(tstate, p)
    log(f'ab R3 rank-1 snapshot {p.name}')

def load_state(path) -> dict:
    return _load(path)
