"""wb-night: parse_ben mark_removals and lex_suspect with deletions (ECI_BEN_LEX_DEL)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eciocr', 'ocr'))
import parse_ben as P  # noqa: E402


def test_mark_removals():
    assert P.mark_removals('মুহাঃ') == {'মহাঃ'}
    assert P.mark_removals('সাঁহা') == {'সাহা'}
    assert 'পাথ' in P.mark_removals('পার্থ')
    assert P.mark_removals('দাস') == set()


def test_lex_suspect_deletions(tmp_path):
    lex = tmp_path / 'lex.json'
    lex.write_text(json.dumps({'মহাঃ': 500, 'মুহাঃ': 4, 'সাহা': 900}, ensure_ascii=False))
    P._LEX = None
    assert not P.lex_suspect('মুহাঃ ইসমাইল', str(lex), False)   # production rule: a read mark is never questioned
    assert P.lex_suspect('মুহাঃ ইসমাইল', str(lex), True)
    assert P.lex_suspect('সাঁহা', str(lex), True)
    assert not P.lex_suspect('মহাঃ ইসমাইল', str(lex), True)
    P._LEX = None
