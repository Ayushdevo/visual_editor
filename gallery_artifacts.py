"""Write retrieval galleries bound to the exact checkpoint that embedded them."""
import hashlib
import os
import tempfile
from pathlib import Path
import warnings

import numpy as np


def checkpoint_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_gallery(embeddings, labels, images, classes):
    if any(np.ma.is_masked(value) for value in (embeddings, labels, images, classes)):
        raise ValueError("Gallery artifacts must not contain masked values")
    for name, values in (("embeddings", embeddings), ("labels", labels), ("images", images)):
        if isinstance(values, (tuple, list)) and any(
                isinstance(value, (bool, np.bool_))
                for value in np.asarray(values, dtype=object).flat):
            raise ValueError(f"Gallery {name} must be numeric, not boolean")
    if isinstance(classes, (tuple, list)) and not all(isinstance(name, str) for name in classes):
        raise ValueError("Gallery classes must be strings")
    embeddings, labels, images, classes = map(np.asarray, (embeddings, labels, images, classes))
    if (embeddings.ndim != 2 or 0 in embeddings.shape or embeddings.dtype.kind not in "iuf"
            or not np.isfinite(embeddings).all()):
        raise ValueError("Gallery embeddings must be a nonempty finite numeric matrix")
    if (labels.shape != (len(embeddings),) or labels.dtype.kind not in "iu"
            or images.ndim < 2 or 0 in images.shape or len(images) != len(embeddings)
            or images.dtype.kind not in "iuf" or not np.isfinite(images).all()):
        raise ValueError("Gallery labels and images must align with embedding rows")
    if (classes.ndim != 1 or classes.size == 0 or classes.dtype.kind != "U"
            or not all(name.strip() and name == name.strip() for name in classes)
            or len(np.unique(classes)) != len(classes) or (labels < 0).any() or (labels >= len(classes)).any()):
        raise ValueError("Gallery labels must reference unique classes")
    return embeddings, labels, images, classes


def save_gallery(path, checkpoint, *, embeddings, labels, images, classes):
    embeddings, labels, images, classes = _validate_gallery(embeddings, labels, images, classes)
    target = Path(path)
    if target.suffix != ".npz":
        target = target.with_name(target.name + ".npz")
    checkpoint = Path(checkpoint)
    if (target.resolve() == checkpoint.resolve()
            or (target.exists() and checkpoint.exists() and target.samefile(checkpoint))):
        raise ValueError("Gallery output must not overwrite its model checkpoint")
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent,
                                         prefix=f".{target.name}.", delete=False) as stream:
            staged = Path(stream.name)
            np.savez(stream, embeddings=embeddings, labels=labels, images=images,
                     classes=classes, checkpoint_sha256=checkpoint_fingerprint(checkpoint))
        os.replace(staged, target)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def load_gallery(path, checkpoint, *, expected_classes=None):
    with np.load(path, allow_pickle=False) as gallery:
        if "checkpoint_sha256" in gallery.files:
            fingerprint = gallery["checkpoint_sha256"]
            if fingerprint.shape != () or fingerprint.dtype.kind != "U":
                raise ValueError("Gallery checkpoint fingerprint is malformed")
            if fingerprint.item() != checkpoint_fingerprint(checkpoint):
                raise ValueError("Gallery was built with a different checkpoint. Use artifacts from the same run.")
        else:
            warnings.warn(
                "Legacy gallery has no checkpoint fingerprint; its checkpoint match cannot be verified.",
                stacklevel=2,
            )
        classes = gallery["classes"]
        if expected_classes is not None:
            if np.ma.is_masked(expected_classes) or (isinstance(expected_classes, (list, tuple))
                    and not all(isinstance(name, str) for name in expected_classes)):
                raise ValueError("Checkpoint classes must be unmasked strings")
            if not np.array_equal(classes, expected_classes):
                raise ValueError("Gallery class order differs from the checkpoint")
        return _validate_gallery(gallery["embeddings"], gallery["labels"], gallery["images"], classes)
