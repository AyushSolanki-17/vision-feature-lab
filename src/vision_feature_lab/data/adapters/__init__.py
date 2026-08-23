"""Dataset adapters for Vision Feature Lab.

Adapters translate heterogeneous dataset layouts (text files, CSV/TSV,
COCO JSON) into a unified in-memory representation defined by
:class:`vision_feature_lab.data.adapters.base.DatasetAdapter`. Each adapter
is responsible for parsing metadata, exposing splits, and reporting licensing
and pretraining-overlap evidence.

Example:
    >>> from vision_feature_lab.data.adapters import NABirdsAdapter
    >>> adapter = NABirdsAdapter(root_dir="/data/nabirds")
    >>> adapter.load_metadata()
    True
    >>> len(adapter.get_images())
    48562
"""

from vision_feature_lab.data.adapters.base import (
    AnnotationInventory,
    ClassRecord,
    DatasetAdapter,
    ImageRecord,
    LicensingInfo,
    SplitInfo,
)
from vision_feature_lab.data.adapters.birdsnap import BirdsnapAdapter
from vision_feature_lab.data.adapters.inat2021 import INaturalistAdapter
from vision_feature_lab.data.adapters.nabirds import NABirdsAdapter

__all__ = [
    "DatasetAdapter",
    "ImageRecord",
    "ClassRecord",
    "SplitInfo",
    "AnnotationInventory",
    "LicensingInfo",
    "NABirdsAdapter",
    "BirdsnapAdapter",
    "INaturalistAdapter",
]
