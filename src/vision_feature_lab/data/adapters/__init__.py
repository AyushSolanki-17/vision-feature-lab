"""Dataset adapters for vision feature lab."""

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
