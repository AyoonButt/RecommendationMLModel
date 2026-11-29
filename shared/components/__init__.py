import os
import sys

if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

# Shared components that can be used across microservices
from .MetadataEnhancer import MetadataEnhancer
from .VectorScorer import compute_scores
from .ContentFilter import create_content_filter
from .SocialSignalProcessor import create_social_signal_processor
from .MockRedis import MockRedis
try:
    from .RLEnhancedMetadataEnhancer import RLEnhancedMetadataEnhancer, create_rl_enhanced_metadata_enhancer
except ModuleNotFoundError:
    RLEnhancedMetadataEnhancer = None
    create_rl_enhanced_metadata_enhancer = None

__all__ = [
    'MetadataEnhancer',
    'compute_scores',
    'create_content_filter',
    'create_social_signal_processor',
    'MockRedis',
    'RLEnhancedMetadataEnhancer',
    'create_rl_enhanced_metadata_enhancer'
]