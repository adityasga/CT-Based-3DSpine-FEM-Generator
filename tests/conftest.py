import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_mesh_pipeline.phantom import PhantomSpec, make_phantom  # noqa: E402
from spine_mesh_pipeline.preprocess import clean_labels, preprocess_case  # noqa: E402

IDS = (20, 21, 22, 23, 24, 26, 29, 30, 31)


def load(phantom, labels=None, **kwargs):
    vol = preprocess_case(phantom.ct_img, labels or phantom.label_img, IDS, **kwargs)
    vol.labels, _ = clean_labels(vol.labels, IDS)
    return vol


@pytest.fixture(scope="session")
def phantom():
    """L4, L5 and the sacrum: small enough to keep the tests quick."""
    return make_phantom(PhantomSpec(levels=(23, 24), hips=False))


@pytest.fixture(scope="session")
def volume(phantom):
    return load(phantom)
