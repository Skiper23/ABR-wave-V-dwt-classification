import numpy as np
import pickle
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Any

from src.features.similarity_features import SimilarityFeatureExtractor
from src.utils.logging_utils import get_logger
from src.utils.config_logger import log_run_configuration

logger = get_logger(__name__)


class SVMBinaryClassifier:
    """Binary SVM classifier for Wave V detection."""
    
    def __init__(self, config=None):
        from src.config.config_manager import get_config
        self.config = config or get_config()
        
        self.feature_extractor = SimilarityFeatureExtractor(self.config)
        self.scaler = StandardScaler()
        self.svm_classifier = None
        self.is_fitted = False
        self.last_grid_search = None  # Stores GridSearchCV with all tested models
        self.last_grid_search_path = None  # Path to serialized GridSearchCV
    
    def prepare_training_data(
        self,
        images: List[np.ndarray],
        labels: List[int],
        use_parallel: bool = False  # Deprecated - CPU parallel mode is always active
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data using CPU parallel processing.
        
        Args:
            images: list of ABR images
            labels: list of labels (1=Wave V present, 0=absent)
            use_parallel: DEPRECATED - CPU parallel mode is always active
        
        Returns:
            (X_scaled, y) - features and labels
        """
        logger.info(f"Extracting features from {len(images)} images...")
        logger.info("Using CPU PARALLEL PROCESSING (optimal for small ABR images)")
        
        X = self.feature_extractor.extract_features_batch(images)
        y = np.array(labels)
        
        logger.info(f"Features extracted: X.shape={X.shape}, y.shape={y.shape}")
        
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def train(
        self,
        images: List[np.ndarray],
        labels: List[int],
        optimize_hyperparams: bool = False  # DISABLED - fixed parameters from config
    ) -> None:

        logger.info("=" * 60)
        logger.info("BINARY CLASSIFIER TRAINING")
        logger.info("=" * 60)
        
        X, y = self.prepare_training_data(images, labels)
        
        unique_classes = np.unique(y)
        n_classes = len(unique_classes)
        
        if n_classes < 2:
            error_msg = f"Insufficient number of classes in training data. Found {n_classes} class: {unique_classes}. SVM requires at least 2 classes."
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        logger.info(f"Number of classes: {n_classes}")
        logger.info(f"Classes: {unique_classes}")
        logger.info(f"Class distribution: {np.bincount(y)}")
        
        self.X_train = X
        self.y_train = y

        kernel = self.config.svm_kernel[0] if isinstance(self.config.svm_kernel, list) else self.config.svm_kernel
        C = self.config.svm_C[0] if isinstance(self.config.svm_C, list) else self.config.svm_C
        gamma = self.config.svm_gamma[0] if isinstance(self.config.svm_gamma, list) else self.config.svm_gamma
        class_weight = self.config.svm_class_weight[0] if isinstance(self.config.svm_class_weight, list) else self.config.svm_class_weight
        
        logger.info("\n" + "=" * 70)
        logger.info("SVM TRAINING (parameters from config.yaml)")
        logger.info("=" * 70)
        logger.info(f"   kernel = {kernel}")
        logger.info(f"   C = {C}")
        logger.info(f"   gamma = {gamma}")
        logger.info(f"   class_weight = {class_weight}")
        logger.info(f"   Number of samples: {len(self.X_train)}")
        logger.info(f"   Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        import time
        t0 = time.time()
        
        self.svm_classifier = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            random_state=self.config.random_state,
            probability=True
        )
        
        logger.info("\n   Fit SVM...")
        self.svm_classifier.fit(self.X_train, self.y_train)
        
        t_train = time.time() - t0
        logger.info(f"\n   Training completed in {t_train:.2f}s ({t_train/60:.2f} min)")
        logger.info(f"   Support vectors: {len(self.svm_classifier.support_)}")
        logger.info("=" * 70)
        
        self.is_fitted = True

        try:
            svm_params = None
            if hasattr(self.svm_classifier, "get_params"):
                try:
                    svm_params = self.svm_classifier.get_params()
                except Exception:
                    svm_params = str(self.svm_classifier)

            scaler_info = {}
            if hasattr(self.scaler, "mean_"):
                try:
                    scaler_info["mean_"] = getattr(self.scaler, "mean_").tolist()
                except Exception:
                    scaler_info["mean_"] = str(getattr(self.scaler, "mean_", None))
            if hasattr(self.scaler, "scale_"):
                try:
                    scaler_info["scale_"] = getattr(self.scaler, "scale_").tolist()
                except Exception:
                    scaler_info["scale_"] = str(getattr(self.scaler, "scale_", None))

            run_cfg = {
                "optimize_hyperparams": bool(optimize_hyperparams),
                "config_values": {
                    "test_size": self.config.test_size,
                    "random_state": self.config.random_state,
                },
                "svm_params": svm_params,
                "scaler": scaler_info,
                "data_shapes": {"X_shape": X.shape, "y_shape": y.shape}
            }

            log_path = str(self.config.logs_dir / "run_config.log")
            extra_files = [str(self.config.wavelets_dir)] if hasattr(self.config, "wavelets_dir") else None
            human = f"SVMBinaryClassifier.train: optimize={optimize_hyperparams} | trained_samples={len(self.X_train)}"
            log_run_configuration(log_path=log_path, run_config=run_cfg, model_paths=None, extra_files=extra_files, human_append=human)
        except Exception as e:
            logger.warning(f"Could not write configuration to log: {e}")
        
        return  

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Prediction for a single image.
        
        Args:
            image: ABR image
        
        Returns:
            dictionary with prediction results, including best-matching template
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained.")
        
        features = self.feature_extractor.extract_features(image)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        prediction = self.svm_classifier.predict(features_scaled)[0]
        probability = self.svm_classifier.predict_proba(features_scaled)[0]
        confidence = self.svm_classifier.decision_function(features_scaled)[0]
        
        best_match = self.feature_extractor.get_last_best_match()
        
        return {
            'wave_v_present': bool(prediction),
            'probability': float(probability[1]),
            'confidence': float(confidence),
            'best_match_intensity': best_match.get('intensity'),
            'best_match_correlation': best_match.get('correlation', 0.0),
            'all_template_correlations': best_match.get('all_correlations', {})
        }
    
    def save_model(self, filepath: Path):
        """Save trained model."""
        model_data = {
            'svm_classifier': self.svm_classifier,
            'scaler': self.scaler,
            'config': self.config,
            'is_fitted': self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved: {filepath}")
    
    def load_model(self, filepath: Path):
        """Load saved model."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.svm_classifier = model_data['svm_classifier']
        self.scaler = model_data['scaler']
        self.is_fitted = model_data['is_fitted']
        
        logger.info(f"Model loaded: {filepath}")
