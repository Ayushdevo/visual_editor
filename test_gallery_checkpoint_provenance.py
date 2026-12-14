import numpy as np
import pytest

from gallery_artifacts import load_gallery, save_gallery


def fixtures(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"model A checkpoint")
    path = tmp_path / "gallery.npz"
    data = {
        "embeddings": np.array([[0.0, 1.0], [1.0, 0.0]]),
        "labels": np.array([0, 1]),
        "images": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "classes": ["apple", "pear"],
    }
    return checkpoint, path, data


def test_gallery_verifies_exact_checkpoint_contents_not_just_dimensions(tmp_path):
    checkpoint, path, data = fixtures(tmp_path)
    save_gallery(path, checkpoint, **data)
    for array, expected in zip(load_gallery(path, checkpoint, expected_classes=data["classes"]),
                               data.values(), strict=True):
        np.testing.assert_array_equal(array, expected)
    checkpoint.write_bytes(b"model B checkpoint")
    with pytest.raises(ValueError, match="different checkpoint"):
        load_gallery(path, checkpoint, expected_classes=data["classes"])


def test_legacy_gallery_still_loads_with_warning_but_checks_class_order(tmp_path):
    checkpoint, path, data = fixtures(tmp_path)
    np.savez(path, **data)
    with pytest.warns(UserWarning, match="has no checkpoint fingerprint"):
        load_gallery(path, checkpoint, expected_classes=data["classes"])
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="class order"):
        load_gallery(path, checkpoint, expected_classes=["pear", "apple"])


def test_malformed_fingerprint_is_not_a_legacy_gallery(tmp_path):
    checkpoint, path, data = fixtures(tmp_path)
    np.savez(path, **data, checkpoint_sha256=["fake"])
    with pytest.raises(ValueError, match="fingerprint is malformed"):
        load_gallery(path, checkpoint)
