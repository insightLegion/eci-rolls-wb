"""serial_suffix (ECI_SERIAL_SUFFIX): a serial read with extra leading digits ('71' for 1, '7728' for 28: West Bengal SSR 2025
print, serial frame of a different width in each box) takes the reading's own suffix when the sequence confirms it."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eciocr", "prod"))
import eci_ocr as E  # noqa: E402


def recs(serials):
    return [{"serial_no": s, "flags": [], "readings": {}} for s in serials]


def test_real_sequence_s25_2025_ac1_part1():
    # first 13 readings as printed in that PDF; 14-20 has two bad readings in a row ('118', '719'), as at 30-31 there
    r = recs(["71", "2", "773", "4", "5", "6", "7", "8", "9", "10", "11", "712", "13", "14", "15", "7716", "17", "118", "719", "20"])
    assert E.serial_suffix(r) == 6
    assert [x["serial_no"] for x in r] == [str(i) for i in range(1, 21)]
    assert r[0]["serial_by_suffix"] == "71" and "serial_by_suffix" not in r[1]
    assert E.serial_check(r)["records_equal_last"]


def test_no_change_without_sequence_support():
    r = recs(["1", "2", "73", "9", "10"])     # '73' ends with 3, but the next serial (9) does not confirm 3
    assert E.serial_suffix(r) == 0 and r[2]["serial_no"] == "73"
    r = recs(["1", "2", "3", "4"])
    assert E.serial_suffix(r) == 0
    r = recs(["1", "2", "33", "4"])           # '33' ends with 3 and the neighbours agree: the reading's suffix
    assert E.serial_suffix(r) == 1 and r[2]["serial_no"] == "3"
    r = recs(["1", "2", "", "4"])             # nothing read: nothing to take a suffix from
    assert E.serial_suffix(r) == 0 and r[2]["serial_no"] == ""
