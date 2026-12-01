"""box_train.py JSON: run job4 r3 trainer (j4r3_crnn._train, the trainer of the engK11 models) on the Vast box without Modal.
A stub 'modal' module makes the decorators no-ops; /vol is a plain directory with the eci-crnn layout. JSON = {"run": .., kw..}."""
import json, sys, types
m = types.ModuleType('modal')
class _Obj:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return _Obj()
    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k: return a[0]
        return _Obj()
class _App:
    def __init__(self, *a, **k): pass
    def function(self, *a, **k): return lambda f: f
    def local_entrypoint(self, *a, **k): return lambda f: f
m.App = _App
m.Volume = types.SimpleNamespace(from_name=lambda *a, **k: types.SimpleNamespace(commit=lambda: None, reload=lambda: None))
m.Image = types.SimpleNamespace(debian_slim=lambda *a, **k: _Obj())
sys.modules['modal'] = m
sys.path.insert(0, '/root/kit')
import j4r3_crnn   # noqa: E402
kw = json.load(open(sys.argv[1])); run = kw.pop('run')
print(j4r3_crnn._train(run, **kw))
