"""Compatibility facade exposing core BirdCull operations."""
from .catalog import Library, trash_photos
from .focus import (
    aggregate_subject_scores,
    assess_subject_focus,
    detect_salient_subject_region,
    quality,
    subject_quality,
)
from .grouping import group_photos, scene_distance, scene_feature
from .models import Photo
from .raw_io import RAW, SUPPORTED, discover, embedded_preview, metadata, read_image, read_metadata, signature

__all__ = [
    'Library',
    'Photo',
    'RAW',
    'SUPPORTED',
    'aggregate_subject_scores',
    'assess_subject_focus',
    'detect_salient_subject_region',
    'discover',
    'embedded_preview',
    'group_photos',
    'metadata',
    'quality',
    'read_image',
    'read_metadata',
    'scene_distance',
    'scene_feature',
    'signature',
    'subject_quality',
    'trash_photos',
]
