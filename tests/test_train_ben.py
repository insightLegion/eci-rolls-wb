"""train_ben: charset mapping, CTC greedy decode, label filtering, engine-equal input and decode, Vast watchdog decisions."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'train_ben'), os.path.join(ROOT, 'train_ben', 'vast'), os.path.join(ROOT, 'eciocr', 'prod')]
import crnn as C  # noqa: E402

CH = C.load_charset()
CMAP = {c: i + 1 for i, c in enumerate(CH)}


def test_charset_is_lbr5():
    assert len(CH) == 186 and CH[0] == ' ' and CMAP[' '] == 1 and 'ক' in CMAP
    assert len(set(CH)) == len(CH)


def test_norm_text_nfc_and_joiners():
    s = 'বাড়ি‌  নম্বর '          # precomposed ড় (U+09DC) -> ড + nukta under NFC
    t = C.norm_text(s)
    assert t == 'বাড়ি নম্বর'
    assert C.encode(t, CMAP) is not None


def test_encode_off_charset():
    assert C.encode('নাম', CMAP) == [CMAP['ন'], CMAP['া'], CMAP['ম']]
    assert C.encode('नाम', CMAP) is None   # Devanagari


def test_filter_labels():
    rows = [dict(text='নাম : রহিম', field='name'), dict(text='  ', field='name'), dict(text='नाम', field='name'),
            dict(text='বয়স : 45', field='age')]
    kept, n = C.filter_labels(rows, CMAP)
    assert [r['text'] for r in kept] == ['নাম : রহিম', 'বয়স : 45'] and n == {'empty': 1, 'off_charset': 1, 'field': 0}
    kept, n = C.filter_labels(rows, CMAP, fields={'age'})
    assert len(kept) == 1 and n['field'] == 2


def test_greedy_decode():
    a, b = CMAP['ক'], CMAP['া']
    assert C.greedy_decode([0, a, a, 0, a, b, b, 0], CH) == 'ককা'
    assert C.greedy_decode([], CH) == ''


def test_input_and_decode_match_engine():
    """Our to_input/pad_batch/decode_batch give the exact array and text that eci_ocr.Engines._crnn_batch gives."""
    import eci_ocr
    rng = np.random.default_rng(0)
    ims = [rng.integers(0, 256, (h, w), dtype=np.uint8) for h, w in ((22, 180), (30, 90), (18, 400))]
    seen = {}

    class Sess:
        def get_inputs(s):
            return [type('I', (), {'shape': ['b', 1, 48, 'w'], 'name': 'x'})()]

        def run(s, _, feed):
            X = feed['x']; seen['X'] = X
            T = X.shape[3] // 4
            L = np.random.default_rng(1).normal(size=(X.shape[0], T, len(CH) + 1)).astype(np.float32)
            seen['L'] = L
            return [L]
    out = eci_ocr.Engines._crnn_batch(Sess(), 'x', CH, ims)
    xs = [C.to_input(im) for im in ims]
    assert np.array_equal(C.pad_batch(xs), seen['X'])
    assert C.decode_batch(seen['L'], [x.shape[1] for x in xs], CH) == [o[0] for o in out]


def _inst(i, label, dph=0.5, hours=1.0, now=1e6):
    return dict(id=i, label=label, dph_total=dph, start_date=now - hours * 3600, actual_status='running')


def test_watchdog_decisions():
    import watchdog as W
    now = 1e6
    mine = [_inst(1, 'trideep-ben-a', 0.5, 4, now), _inst(2, 'trideep-ben-b', 0.3, 2, now)]
    other = [_inst(3, 'eci-3090x4', 5.0, 100, now), _inst(4, None, 5.0, 100, now)]
    cfg = dict(stop_at=22.0, credit_drop=24.0, max_hours=12.0)
    # under budget: nothing
    d = W.decide(mine + other, {}, credit=118.0, baseline=120.0, now=now, **cfg)
    assert d['kill'] == [] and round(d['spend'], 2) == 2.6
    # spend over stop_at (seen-before spend of a destroyed box counts too)
    d = W.decide(mine + other, {'99': 20.0}, credit=118.0, baseline=120.0, now=now, **cfg)
    assert sorted(d['kill']) == [1, 2] and 'spend' in d['reason']
    # credit drop (whatever spent it) kills only trideep-ben-* boxes
    d = W.decide(mine + other, {}, credit=95.0, baseline=120.0, now=now, **cfg)
    assert sorted(d['kill']) == [1, 2] and 'credit' in d['reason']
    # credit unknown (API failure) does not kill by itself
    d = W.decide(mine, {}, credit=None, baseline=120.0, now=now, **cfg)
    assert d['kill'] == []
    # one box over max hours: only that one
    d = W.decide([_inst(1, 'trideep-ben-a', 0.2, 13, now), _inst(2, 'trideep-ben-b', 0.2, 1, now)], {}, credit=119.0, baseline=120.0, now=now, **cfg)
    assert d['kill'] == [1] and 'hours' in d['reason']
    # never a box without the prefix, even when everything is over
    d = W.decide(other, {}, credit=0.0, baseline=120.0, now=now, **cfg)
    assert d['kill'] == []
