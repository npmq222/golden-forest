import json

from goldenforest.trials import record


def test_record_appends_with_ids(tmp_path):
    log = tmp_path / "trials.jsonl"
    a = record("B", {"k": 6}, {"2020": {"ic": 0.01}}, log=log, allow_dirty=True)
    b = record("B", {"k": 7}, {"2020": {"ic": 0.02}}, fixes=a, log=log, allow_dirty=True)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert (a, b) == ("T00001", "T00002") and rows[1]["fixes"] == "T00001"
    assert rows[0]["config_sha256"] != rows[1]["config_sha256"] and len(rows[0]["commit"]) == 40
