"""Write retrieval galleries bound to the exact checkpoint that embedded them."""
import hashlib
from pathlib import Path
import warnings

import numpy as np


def checkpoint_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_gallery(path, checkpoint, *, embeddings, labels, images, classes):
    np.savez(path, embeddings=embeddings, labels=labels, images=images,
             classes=np.asarray(classes), checkpoint_sha256=checkpoint_fingerprint(checkpoint))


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
        if expected_classes is not None and not np.array_equal(classes, expected_classes):
            raise ValueError("Gallery class order differs from the checkpoint")
        return gallery["embeddings"], gallery["labels"], gallery["images"], classes
