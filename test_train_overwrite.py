import sys
import pytest
import train


def test_training_refuses_to_destroy_existing_run(tmp_path, monkeypatch):
    sentinel = tmp_path / "best.pt"
    sentinel.write_bytes(b"trained model")
    monkeypatch.setattr(sys, "argv", ["train.py", "--out", str(tmp_path), "--device", "cpu"])
    monkeypatch.setattr(train, "load", lambda *a: pytest.fail("Must not download before output validation"))
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert sentinel.read_bytes() == b"trained model"
    assert not (tmp_path / "config.json").exists()
