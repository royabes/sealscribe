from app.merge import merge


def test_merge_attributes_by_overlap():
    tr = [{"start": 0, "end": 2, "text": "a"}, {"start": 2, "end": 4, "text": "b"}]
    di = [{"speaker": "S0", "start": 0, "end": 2}, {"speaker": "S1", "start": 2, "end": 4}]
    lines = merge(tr, di)
    assert [line["speaker"] for line in lines] == ["S0", "S1"]


def test_merge_picks_max_overlap():
    tr = [{"start": 0, "end": 3, "text": "x"}]
    di = [{"speaker": "S0", "start": 0, "end": 1}, {"speaker": "S1", "start": 1, "end": 3}]
    assert merge(tr, di)[0]["speaker"] == "S1"  # 2s overlap beats 1s


def test_merge_unknown_when_no_overlap():
    tr = [{"start": 10, "end": 12, "text": "x"}]
    di = [{"speaker": "S0", "start": 0, "end": 2}]
    assert merge(tr, di)[0]["speaker"] == "UNKNOWN"
