import numpy as np
import cv2
from scipy import signal as scipy_signal
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import cupy as cp
    from cupyx.scipy import signal as cupy_signal
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

from src.features.base_extractor import BaseFeatureExtractor
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class SimilarityFeatureExtractor(BaseFeatureExtractor):
    
    def __init__(self, config=None, use_parallel=True, max_workers=None, use_gpu=False):
        """
        Args:
            config: Project configuration
            use_parallel: Use parallel CPU template processing (default True)
            max_workers: Number of worker threads (None = all available CPU threads)
            use_gpu: DISABLED - for small ABR images (<200px), CPU is faster
        """
        super().__init__(config)
        self.templates_2d = self._load_wavelet_templates()
        self._last_best_match = None  # Cache for the latest best match

        self.use_gpu = False
        self.templates_gpu = {}
        
        logger.info("Using CPU parallel processing (optimal for small ABR images)")
        
        self.use_parallel = use_parallel
        import multiprocessing as mp
        self.max_workers = max_workers or max(1, (mp.cpu_count() or 1) - 4)
    
    def _load_wavelet_templates(self) -> Dict[int, np.ndarray]:
        templates = {}
        
        for intensity in self.config.intensities:
            wavelet_path = self.config.get_wavelet_path(intensity)
            
            if not wavelet_path.exists():
                logger.warning(f"Missing template for {intensity} dB: {wavelet_path}")
                continue
            
            try:
                template = np.load(wavelet_path)
                templates[intensity] = template
                logger.debug(f"Loaded template {intensity} dB: shape={template.shape}")
            except Exception as e:
                logger.error(f"Template loading error for {intensity} dB: {e}")
        
            logger.info(f"Loaded {len(templates)} wavelet templates")
        return templates
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        processed_img = self._preprocess_image(image)
        
        similarity_features = self._compute_template_similarities(processed_img)
        
        global_features = self._extract_global_image_features(processed_img)
        
        feature_vector = np.concatenate([
            similarity_features,
            global_features
        ])
        
        return feature_vector
    
    def extract_features_batch(self, images: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
        n_images = len(images)
        
        if n_images == 0:
            return np.array([])
        
        logger.info(f"PARALLEL processing: {n_images} images on {self.max_workers} threads...")
        from tqdm import tqdm
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        features_list = [None] * n_images
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {executor.submit(self.extract_features, img): idx 
                            for idx, img in enumerate(images)}
            
            with tqdm(total=n_images, desc="Feature extraction (PARALLEL)", unit="img") as pbar:
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    features_list[idx] = future.result()
                    pbar.update(1)
        
        return np.array(features_list)
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
        
        normalized = binary.astype(float) / 255.0
        
        return normalized
 
    def _compute_single_template_similarity(
        self, 
        image: np.ndarray, 
        intensity: int, 
        template: np.ndarray
    ) -> tuple:
        """
        Compute similarity for ONE template (helper for parallel execution).
        
        Args:
            image: Input image
            intensity: Template intensity
            template: 2D template
        
        Returns:
            (intensity, max_corr, mean_corr, std_corr)
        """
        correlation_2d = scipy_signal.correlate2d(
            image, template, mode='valid'
        )
        
        img_norm = np.linalg.norm(image)
        template_norm = np.linalg.norm(template)
        
        if img_norm > 0 and template_norm > 0:
            corr_normalized = correlation_2d / (img_norm * template_norm)
        else:
            corr_normalized = np.zeros_like(correlation_2d)
        
        max_corr = np.max(corr_normalized) if corr_normalized.size > 0 else 0.0
        mean_corr = np.mean(corr_normalized) if corr_normalized.size > 0 else 0.0
        std_corr = np.std(corr_normalized) if corr_normalized.size > 0 else 0.0
        
        return (intensity, max_corr, mean_corr, std_corr)
    
    def _compute_template_similarities(self, image: np.ndarray) -> np.ndarray:
        """
        Compute image similarity against all 2D templates.
        
        OPTIMIZATION: Parallel template processing (ThreadPoolExecutor)
        - Each template in a separate thread
        - 10 templates -> 10 threads -> ~10x speedup
        - Templates are immutable (read-only) -> safe across threads
        
        Returns:
            similarity feature vector
        """
        results_dict = {}  # intensity -> (max_corr, mean_corr, std_corr)
        all_max_correlations = {}
        
        if self.use_parallel and len(self.templates_2d) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_intensity = {}
                
                for intensity in self.config.intensities:
                    if intensity not in self.templates_2d:
                        results_dict[intensity] = (0.0, 0.0, 0.0)
                        all_max_correlations[intensity] = 0.0
                        continue
                    
                    template = self.templates_2d[intensity]
                    future = executor.submit(
                        self._compute_single_template_similarity,
                        image, intensity, template
                    )
                    future_to_intensity[future] = intensity
                
                for future in as_completed(future_to_intensity):
                    intensity, max_corr, mean_corr, std_corr = future.result()
                    results_dict[intensity] = (max_corr, mean_corr, std_corr)
                    all_max_correlations[intensity] = max_corr
        else:
            for intensity in self.config.intensities:
                if intensity not in self.templates_2d:
                    results_dict[intensity] = (0.0, 0.0, 0.0)
                    all_max_correlations[intensity] = 0.0
                    continue
                
                template = self.templates_2d[intensity]
                intensity, max_corr, mean_corr, std_corr = self._compute_single_template_similarity(
                    image, intensity, template
                )
                results_dict[intensity] = (max_corr, mean_corr, std_corr)
                all_max_correlations[intensity] = max_corr
        
        similarity_features = []
        best_match_intensity = None
        best_match_correlation = -1.0
        
        for intensity in self.config.intensities:
            max_corr, mean_corr, std_corr = results_dict.get(intensity, (0.0, 0.0, 0.0))
            similarity_features.extend([max_corr, mean_corr, std_corr])
            
            if max_corr > best_match_correlation:
                best_match_correlation = max_corr
                best_match_intensity = intensity
        
        self._last_best_match = {
            'intensity': best_match_intensity,
            'correlation': best_match_correlation,
            'all_correlations': all_max_correlations
        }
        
        return np.array(similarity_features)
    
    def get_last_best_match(self) -> Dict:
        if self._last_best_match is None:
            return {'intensity': None, 'correlation': 0.0, 'all_correlations': {}}
        return self._last_best_match.copy()
    
    def _extract_global_image_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        
        features.append(np.mean(image))
        features.append(np.std(image))
        features.append(np.var(image))
        features.append(np.max(image))
        features.append(np.min(image))
        
        moments = cv2.moments(image)
        features.append(moments['m00'])  # area
        features.append(moments['mu02'])  # variance in y
        features.append(moments['mu20'])  # variance in x
        
        return np.array(features)
    
    def get_best_matching_intensity(self, image: np.ndarray) -> Dict[str, any]:
        processed_img = self._preprocess_image(image)
        
        correlations = {}
        
        for intensity in self.config.intensities:
            if intensity not in self.templates_2d:
                continue
            
            template = self.templates_2d[intensity]
            img_resized = cv2.resize(processed_img, template.shape[::-1])
            
            correlation_2d = scipy_signal.correlate2d(
                img_resized, template, mode='valid'
            )
            
            img_norm = np.linalg.norm(img_resized)
            template_norm = np.linalg.norm(template)
            
            if img_norm > 0 and template_norm > 0:
                corr_normalized = correlation_2d / (img_norm * template_norm)
                max_corr = np.max(corr_normalized)
            else:
                max_corr = 0.0
            
            correlations[intensity] = max_corr
        
        if not correlations:
            return {
                'predicted_intensity': None,
                'confidence': 0.0,
                'all_correlations': {}
            }
        
        best_intensity = max(correlations, key=correlations.get)
        
        sorted_correlations = sorted(correlations.items(), 
                                     key=lambda x: x[1], 
                                     reverse=True)
        
        return {
            'predicted_intensity': best_intensity,
            'confidence': correlations[best_intensity],
            'all_correlations': correlations,
            'top_3_candidates': sorted_correlations[:3]
        }
