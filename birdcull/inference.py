"""Compatibility facade for inference helpers and analysis engines."""
from .birdid import (
    BirdAnalysisEngine,
    CustomBirdIDAPIProvider,
    DongniaoAPIProvider,
    LocalBirdID,
    TimmClassifier,
    analyze_non_bird_focus,
    area,
    choose_device,
    deduplicate,
    filter_boxes,
    intersection,
    iou,
    rerank_photo_for_location,
    simplify_polygon,
)

__all__ = [
    'BirdAnalysisEngine',
    'CustomBirdIDAPIProvider',
    'DongniaoAPIProvider',
    'LocalBirdID',
    'TimmClassifier',
    'analyze_non_bird_focus',
    'area',
    'choose_device',
    'deduplicate',
    'filter_boxes',
    'intersection',
    'iou',
    'rerank_photo_for_location',
    'simplify_polygon',
]
