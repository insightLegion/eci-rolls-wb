"""train_ben/make_lines.py: the pure labelling rules (value replacement, agree / xroll, box filters). Offline, no OCR."""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'train_ben'))
import make_lines as M  # noqa: E402

LINES = {'serial': '9', 'epic': 'NEV1667500', 'line0': 'নাম : মামুনি অধিকারী', 'line1': 'স্বামীর নাম: সুভাষ অধিকারী',
         'line2': 'বাড়ির নং : n0254', 'line3': 'বয়স : 29 লিঙ্গ : মহিলা'}
REC = dict(roll='S25-2026-DR', page=3, box=1, code='', serial_no='9', epic='NEV1667500', name='মামুনি অধিকারী',
           relation_label='স্বামীর নাম', relation_name='সুভাষ অধিকারী', house_no='n0254', age='29', gender='মহিলা', flags=[],
           line_reads={'crnn_a': dict(LINES), 'crnn_b': dict(LINES), 'tess': dict(LINES, line2='বাড়ির নং :10254')})


def rec(**kw):
    r = copy.deepcopy(REC); r.update(kw); return r


def by_field(out):
    return {f: (t, s) for _, f, t, s, _ in out}


def test_agree_keeps_prefix_and_value():
    out = by_field(M.label_box(rec(), {}))
    assert out['name'] == ('নাম : মামুনি অধিকারী', 'agree')
    assert out['relation'] == ('স্বামীর নাম: সুভাষ অধিকারী', 'agree')
    assert out['age'] == ('বয়স : 29 লিঙ্গ : মহিলা', 'agree')
    assert out['epic'] == ('NEV1667500', 'agree') and out['serial'] == ('9', 'agree')


def test_value_replaced_in_majority_read():
    r = rec()
    r['line_reads']['crnn_b']['line3'] = 'বয়স : 29 লিঙ্গ : পুরু'   # the quarter CRNN drops the last mark; the value is confirmed
    r['line_reads']['crnn_a']['line3'] = 'বয়স : 29 লিঙ্গ : পুরু'
    out = by_field(M.label_box(rec(gender='পুরুষ', line_reads=r['line_reads']), {}))
    assert out['age'] == ('বয়স : 29 লিঙ্গ : পুরুষ', 'agree')
    assert M.line_text('age', 'বয়স : ২৯ লিঙ্গ : মহিলা', {'age': '29', 'gender': 'মহিলা'}) == 'বয়স : ২৯ লিঙ্গ : মহিলা'


def test_flagged_field_without_other_roll_is_dropped():
    out = by_field(M.label_box(rec(flags=['house_no', 'name']), {}))
    assert 'house' not in out and 'name' not in out and 'relation' in out


def test_xroll_house_from_other_roll():
    other = dict(roll='S25-2025-FIR', epic='NEV1667500', house_no='n0254', name='মামুনি অধিকারী', flags=[])
    idx = M.build_index([rec(flags=['house_no']), other])
    out = by_field(M.label_box(rec(flags=['house_no']), idx))
    assert out['house'] == ('বাড়ির নং : n0254', 'xroll')


def test_xroll_same_roll_or_flagged_other_does_not_count():
    same = dict(REC, flags=['house_no'])
    flagged = dict(roll='S25-2025-DR', epic='NEV1667500', house_no='n0254', flags=['house_no'])
    out = by_field(M.label_box(rec(flags=['house_no']), M.build_index([same, flagged])))
    assert 'house' not in out


def test_xroll_needs_plausible_value():
    other = dict(roll='S25-2025-FIR', epic='NEV1667500', name='সুমিতা রায়চৌধুরী', flags=[])   # another person's name: dropped
    out = by_field(M.label_box(rec(flags=['name']), M.build_index([other])))
    assert 'name' not in out
    near = dict(other, name='মামুনী অধিকারী')   # one mark from the read: dropped while both CRNNs agree on 'মামুনি' (another print)
    assert 'name' not in by_field(M.label_box(rec(flags=['name']), M.build_index([near])))
    r = rec(flags=['name'])
    r['line_reads']['crnn_b']['line0'] = 'নাম : মামুনু অধিকারী'   # the CRNNs disagree: the near value is kept
    out = by_field(M.label_box(r, M.build_index([near])))
    assert out['name'] == ('নাম : মামুনী অধিকারী', 'xroll')


def test_xroll_age_same_year_only():
    r = rec(flags=['age'])
    r['line_reads']['crnn_b']['line3'] = 'বয়স : 28 লিঙ্গ : মহিলা'
    other25 = dict(roll='S25-2025-DR', epic='NEV1667500', age='29', gender='মহিলা', flags=[])
    assert 'age' not in by_field(M.label_box(r, M.build_index([other25])))
    other26 = dict(other25, roll='S25-2026-FIR')
    assert by_field(M.label_box(r, M.build_index([other26])))['age'] == ('বয়স : 29 লিঙ্গ : মহিলা', 'xroll')


def test_xroll_epic_resolved_from_engine_read():
    r = rec(flags=['epic'], epic='NEV1667S00')
    other = dict(roll='S25-2026-FIR', epic='NEV1667500', name='মামুনি অধিকারী', flags=[])
    out = by_field(M.label_box(r, M.build_index([other])))
    assert out['epic'] == ('NEV1667500', 'xroll')
    assert out['name'][1] == 'agree'
    assert M.resolve_epic(r, {}) == (None, None)   # no other roll: a flagged EPIC gives no label


def test_code_q_and_wrap_boxes_give_only_xroll():
    assert M.label_box(rec(code='Q'), {}) == []
    r = rec(flags=['house_no'])
    r['line_reads']['crnn_a']['line4'] = r['line_reads']['crnn_b']['line4'] = 'DELETED'
    other = dict(roll='S25-2025-DR', epic='NEV1667500', house_no='n0254', flags=[])
    out = by_field(M.label_box(r, M.build_index([other])))
    assert set(out) == {'house'} and out['house'][1] == 'xroll'


def test_relation_label_must_match():
    assert M.line_text('rel', 'পিতার নাম: সুভাষ অধিকারী', {'relation_label': 'স্বামীর নাম', 'relation_name': 'x'}) is None


def test_sampling_is_by_crop_hash():
    assert M.keep_agree('00000004' + '0' * 24, 'name') and not M.keep_agree('00000005' + '0' * 24, 'name')


def test_xroll_value_must_be_the_whole_read_value():
    r = rec(flags=['name'])
    for e in ('crnn_a', 'crnn_b', 'tess'): r['line_reads'][e]['line0'] = 'নাম : মামুনি অধিকারী য'   # the crop prints a stray 'য'
    other = dict(roll='S25-2025-FIR', epic='NEV1667500', name='মামুনি অধিকারী', flags=[])
    assert 'name' not in by_field(M.label_box(r, M.build_index([other])))
