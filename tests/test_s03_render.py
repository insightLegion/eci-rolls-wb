"""train_ben/s03_render.py: the printed-line labels, the EPIC match and the keep rule. Offline, no OCR."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'train_ben'))
import s03_render as R  # noqa: E402

H = {'epic': 'MBS0262238', 'name': 'তুরি রিকিয়াসন', 'relation_label': 'স্বামীর নাম', 'relation_name': 'বাবুল রিকিয়াসন',
     'house_no': '৯০', 'age': '49', 'gender': 'মহিলা', 'serial_no': '6'}


def test_print_lines_follow_the_text_layer():
    t = R.print_lines(H)   # text layer of AC 114 part 167: 'স্বাামীব় নাম: বাবুল ...', 'বাড়ী নং : ৯০', 'বয়স : 49 লিঙ্গ : মহিলা'
    assert t['name'] == 'নাম : তুরি রিকিয়াসন'
    assert t['rel'] == 'স্বামীর নাম: বাবুল রিকিয়াসন'
    assert t['house'] == 'বাড়ী নং : ৯০' and t['house'] == R.unicodedata.normalize('NFC', t['house'])
    assert t['age'] == 'বয়স : 49 লিঙ্গ : মহিলা' and (t['epic'], t['serial']) == ('MBS0262238', '6')


def test_match_by_epic_read_and_only_one_hit():
    hints = {'MBS0262238': H, 'MBS0467951': dict(H, epic='MBS0467951')}
    reads = {'crnn_a': {'epic': 'IMBS0262238'}, 'tess': {'epic': 'MBS 0262238'}}
    assert R.match({'epic': 'XXX', 'line_reads': reads}, hints) is H          # a read of the EPIC is enough
    assert R.match({'epic': 'MBS0467951', 'line_reads': reads}, hints) is None   # two different hits: no label
    assert R.match({'epic': 'NOPE', 'line_reads': {}}, hints) is None


def test_keep_drops_far_crops():
    lab = 'পিতার নাম: শান্তা প্রসাদ ত্রিপাঠী'   # 33 characters: up to 4 edits kept
    assert R.dist(lab, [lab + ' ', 'xyz']) == 0
    assert R.keep(R.dist(lab, ['পিতার নাম: শান্মা পসাদ ত্িপাঠী']), lab, 'relation')
    assert not R.keep(R.dist(lab, ['পিতার নাম: নিাত (শ্া']), lab, 'relation')   # half of the next line in the crop
    age = 'বয়স : 23 লিঙ্গ : মহিলা'
    assert R.keep(0, age, 'age') and not R.keep(R.dist(age, ['বয়স : 28 লিঙ্গ : মহিলা']), age, 'age')
    assert R.keep(1, '6', 'serial') and not R.keep(2, '6', 'serial')


def test_print_lines_drop_zero_width_joiners():
    assert R.print_lines(dict(H, name='র‍যাব'))['name'] == 'নাম : রযাব'


def test_fix_khanda_only_when_no_read_has_it():
    assert R.fix_khanda('নাম : সনৎ কর', ['নাম : সনত কর', 'নাম : সনত কর']) == 'নাম : সনত কর'
    assert R.fix_khanda('নাম : অভিজিৎ মাল', ['নাম : অভিজিৎ মাল', 'নাম : অভিজিত মাল']) == 'নাম : অভিজিৎ মাল'
    assert R.fix_khanda('নাম : শরৎ', ['নাম : শর']) == 'নাম : শরৎ'   # 'ত' is not closer
