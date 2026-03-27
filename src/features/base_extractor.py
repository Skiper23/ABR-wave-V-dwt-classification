import numpy as np
from abc import ABC, abstractmethod

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class BaseFeatureExtractor(ABC):    
    def __init__(self, config=None):
        from src.config.config_manager import get_config
        self.config = config or get_config()
    
    @abstractmethod
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        pass
