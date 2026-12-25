from types import SimpleNamespace
import pytest
import torch
from quantkit_r3.r3_probe import interval, Probe, make_scout


@pytest.mark.parametrize('budget', [0, .01, .02, .03, .04, .05, None])
def test_probe_interval(budget, monkeypatch):
    t = SimpleNamespace(target=SimpleNamespace(budget_nats=budget), is_fixed=False)
    monkeypatch.delenv('SN56_R3_PROBE', raising=False)
    assert not interval(t, [])
    monkeypatch.setenv('SN56_R3_PROBE', '1')
    assert interval(t, []) == (180 if budget in (0, .01) else 0)
    assert not interval(t, [1])
    t.is_fixed = True
    assert not interval(t, [])


def test_scout_uses_fixed_paired_rows(monkeypatch):
    from quantkit_r3 import qat_run
    monkeypatch.setattr(qat_run, 'Reference', lambda _, rows: rows)
    ref = SimpleNamespace(rows=list(range(1000)))
    sel = make_scout(None, ref, 5)
    assert len(set(sel)) == 96 and sel == make_scout(None, ref, 5)
    assert sel != make_scout(None, ref, 4)
    ref.rows = sel
    assert make_scout(None, ref, 5) is ref


def fixture():
    a = SimpleNamespace(left=1300, scout=1., full=1., size=1250, now=0, saved=[], logs=[], calls=[])
    def read(k):
        assert not torch.is_grad_enabled()
        a.calls.append(k)
        return getattr(a, k)
    def save(p):
        a.saved.append(p)
        return a.size * 1000000
    a.probe = Probe(lambda: read('scout'), lambda: read('full'), lambda: read('size'), save,
                    lambda: a.left, 2000, 240, 1., 1.01, 40000., a.logs.append, lambda: a.now)
    return a


def test_early_skip_and_full_confirmation():
    a = fixture()
    a.scout = 1.6
    a.probe()
    assert a.calls == ['scout']
    a.scout = .99
    a.full = 1.009
    a.probe()
    assert a.calls[-1] == 'full' and not a.saved
    a.full = float('nan')
    a.probe()
    assert not a.saved


def test_persist_better_then_continue_without_overwriting():
    a = fixture()
    a.probe()
    assert a.saved == pytest.approx([1.17351087])
    a.size = 1400
    a.probe()
    assert len(a.saved) == 1
    a.full = .98
    a.probe()
    assert a.saved[-1] == 1 and a.probe.best_estimate == 1400
    a.size = 1000
    a.probe()
    assert len(a.saved) == 2 and a.probe.checks == 3


def test_rejected_file_does_not_set_best():
    a = fixture()
    a.probe.save = lambda _: None
    a.probe()
    assert a.probe.best_estimate == float('inf') and a.probe.writes == 1


def test_preserve_final_time_and_stop_on_error():
    a = fixture()
    a.left = 320
    a.probe()
    assert not a.calls
    a.left = 1500
    a.probe.used = 72
    a.probe()
    assert not a.saved
    a.probe.used = 0
    def fail():
        raise RuntimeError('probe error')
    a.probe.scout = fail
    a.probe()
    assert a.probe.disabled
    a.probe()
    assert a.probe.checks == 2 and not a.saved


def test_training_continues_after_midrun_save():
    import copy
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from quantkit_r3 import qat
    from quantkit_r3.quant import quantize_rtn
    from quantkit_r3.qat_run import Reference

    torch.manual_seed(123)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    orig = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)
    rows = [dict(input_ids=[1, 4, 8, 9, 3, 7], labels=[-100, -100, 8, 9, 3, 7])]
    examples = [(r['input_ids'], r['labels']) for r in rows]
    ref = Reference(orig, rows)
    saved, results = [], []
    for enabled in (False, True):
        model = copy.deepcopy(orig)
        inits = {n + '.weight': quantize_rtn(m.weight.data, 3, 8, False)
                 for n, m in model.named_modules() if n.startswith('model.layers.') and isinstance(m, torch.nn.Linear)}
        layers = qat.wrap(model, inits)
        c = qat.QATConfig(seconds=60, max_steps=5, batch_tokens=32, accum=1,
                          ce_weight=1., prompt_kl=.5, warmup=0., floor=1., lr_rest=0.,
                          train_vocab=False, fused=False, compile=False, compile_layers=False, seed=7,
                          watch_every=1e-9)
        def measure():
            assert not model.training
            return ref.r(model)
        def save(penalty):
            saved.append(penalty)
            return 1000000
        # Deliberately generous fake target to force a save in five CPU steps.
        hook = Probe(measure, measure, lambda: 1., save, lambda: 1400., 2000., 240.,
                     2., 3., 4., lambda _: None) if enabled else None
        torch.manual_seed(173)
        assert qat.train(model, None, layers, examples, c, watch=hook,
                         cache=qat.TeacherCache(0., gpu_gb=0.),
                         teacher_head=orig.lm_head.weight.detach(), log=lambda _: None) == 5
        results.append({n: v.detach().clone() for n, v in model.state_dict().items()})
    assert saved == [1.] and hook.checks >= 2
    assert all(torch.equal(v, results[1][n]) for n, v in results[0].items())
