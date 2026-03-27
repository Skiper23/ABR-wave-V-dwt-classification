"""
Optimized Pipeline - GPU Batch + CPU Parallel
==============================================
Pipeline aligned with GLOBAL OPTIMIZATION RULES.

Execution Order:
1. GPU batch feature extraction (all filters at once) - ONCE
2. GPU feature reduction  
3. Memory-mapped storage
4. CPU parallel model training
5. CPU prediction

Preserves all required outputs:
- Binary Wave V classification
- Per-patient hearing thresholds
- 10x10 threshold matrix
- Percentage of templates influencing decisions
"""
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict
import time
from datetime import datetime
from collections import Counter

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

from src.config.config_manager import ProjectConfig, get_config
from src.data.data_loader import DataLoader
from src.features.gpu_batch_extractor import GPUBatchFeatureExtractor
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class OptimizedPipeline:
    """

    - GPU batch processing with all wavelets
    - Memory-mapped features (no recomputation)
    - CPU parallel training
    - Full reporting (Wave V, thresholds, 10x10 matrix, template influence)
    """
    
    def __init__(
        self,
        config: Optional[ProjectConfig] = None,
        gpu_batch_size: int = 64,
        use_mmap: bool = True,
        cache_dir: Optional[Path] = None
    ):

        self.config = config or get_config()
        self.gpu_batch_size = gpu_batch_size
        self.use_mmap = use_mmap
        
        self.gpu_extractor = GPUBatchFeatureExtractor(
            config=self.config,
            batch_size=gpu_batch_size,
            cache_dir=cache_dir,
            use_mmap=use_mmap
        )
        
        self.scaler = None
        self.model = None
        self.is_fitted = False
        
        logger.info("Optimized Pipeline initialized")
        logger.info(f"   GPU batch size: {gpu_batch_size}")
        logger.info(f"   Memory-mapped: {use_mmap}")
    
    def train(
        self,
        images: List[np.ndarray],
        labels: List[int],
        optimize_hyperparams: bool = False
    ):
        """
        PIPE-2: Train pipeline - features extracted EXACTLY ONCE
        
        Args:
            images: Training images
            labels: Training labels
            optimize_hyperparams: Whether to run grid search
        """
        logger.info("=" * 80)
        logger.info("OPTIMIZED PIPELINE TRAINING")
        logger.info("=" * 80)
        logger.info(f"Training images: {len(images)}")
        logger.info(f"Cache directory: {self.gpu_extractor.cache_dir}")
        
        logger.info("\n[PHASE 1] GPU Batch Feature Extraction...")
        logger.info("Checking for cached features or extracting if needed...")
        start_time = time.time()
        
        X_train, y_train, _ = self.gpu_extractor.extract_and_cache(
            images=images,
            labels=labels,
            cache_name='train',
            return_best_match=False
        )
        
        extraction_time = time.time() - start_time
        logger.info(f"\nFeature extraction phase completed: {extraction_time:.2f}s")
        logger.info(f"   Features shape: {X_train.shape}")
        if extraction_time > 0:
            logger.info(f"   Throughput: {len(images)/extraction_time:.1f} img/s")
        else:
            logger.info("   Throughput: n/a (extraction_time=0)")
        
        unique, counts = np.unique(y_train, return_counts=True)
        class_dist = dict(zip(unique, counts))
        logger.info("\nTraining class distribution:")
        logger.info(f"   Class 0 (No V): {class_dist.get(0, 0)} ({class_dist.get(0, 0)/len(y_train)*100:.1f}%)")
        logger.info(f"   Class 1 (V):    {class_dist.get(1, 0)} ({class_dist.get(1, 0)/len(y_train)*100:.1f}%)")
        
        logger.info("\n[PHASE 2] Training SVM model...")
        start_time = time.time()
        
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)
        
        if optimize_hyperparams:
            from sklearn.model_selection import GridSearchCV, StratifiedKFold
            
            param_grid = {
                'C': [1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
            
            clf = GridSearchCV(
                SVC(kernel='rbf', class_weight='balanced', probability=True),
                param_grid,
                cv=StratifiedKFold(n_splits=3),
                n_jobs=-1,
                verbose=1
            )
            clf.fit(X_scaled, y_train)
            self.model = clf.best_estimator_
            logger.info(f"   Best params: {clf.best_params_}")
        else:
            self.model = SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                class_weight='balanced',
                probability=True
            )
            self.model.fit(X_scaled, y_train)
        
        training_time = time.time() - start_time
        self.is_fitted = True
        
        logger.info(f"Training completed: {training_time:.2f}s")
        logger.info(f"   Total time: {extraction_time + training_time:.2f}s")
    
    def evaluate(
        self,
        images: List[np.ndarray],
        labels: List[int],
        test_loader: Optional[DataLoader] = None
    ) -> Dict:
        """
        Evaluate pipeline with complete reporting:
        - Binary Wave V classification
        - Per-patient hearing thresholds
        - 10x10 matrix
        - Percentage of templates influencing decisions
        
        Args:
            images: Test images
            labels: Test labels
            test_loader: DataLoader for per-patient hearing threshold computation
        
        Returns:
            results: Dictionary with metrics and reports
        """
        if not self.is_fitted:
            raise RuntimeError("Model not trained")
        
        logger.info("=" * 80)
        logger.info("OPTIMIZED PIPELINE EVALUATION")
        logger.info("=" * 80)
        
        logger.info("\n[PHASE 1] GPU Batch Feature Extraction...")
        start_time = time.time()
        
        X_test, y_test, best_match_intensities = self.gpu_extractor.extract_and_cache(
            images=images,
            labels=labels,
            cache_name='test',
            return_best_match=True  # Required for template influence statistics
        )
        
        extraction_time = time.time() - start_time
        logger.info(f"Feature extraction: {extraction_time:.2f}s")
        
        logger.info("\n[PHASE 2] Prediction...")
        start_time = time.time()
        
        X_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_scaled)
        y_proba = self.model.predict_proba(X_scaled)[:, 1]
        
        prediction_time = time.time() - start_time
        logger.info(f"Prediction: {prediction_time:.2f}s")
        
        logger.info("\n[PHASE 3] Computing metrics...")
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_pred': y_pred,
            'y_proba': y_proba,
            'y_test': y_test,
            'best_match_intensities': best_match_intensities,
            'extraction_time': extraction_time,
            'prediction_time': prediction_time
        }
        
        try:
            results['roc_auc'] = roc_auc_score(y_test, y_proba)
        except:
            results['roc_auc'] = None
        
        if best_match_intensities is not None:
            best_match_counter = Counter(best_match_intensities)
            total = len(best_match_intensities)
            
            best_match_distribution = {}
            for intensity in self.config.intensities:
                count = best_match_counter.get(intensity, 0)
                best_match_distribution[int(intensity)] = {
                    'count': count,
                    'percentage': (count / total) * 100 if total > 0 else 0.0
                }
            
            results['best_match_distribution'] = best_match_distribution
            
            logger.info("\nTEMPLATES INFLUENCING DECISIONS (all intensities):")
            for intensity in sorted(best_match_distribution.keys()):
                data = best_match_distribution[intensity]
                logger.info(f"   {intensity:3d} dB: {data['count']:4d} ({data['percentage']:5.1f}%)")
        
        if test_loader is not None:
            patient_results = self._compute_patient_thresholds(
                test_loader, y_pred, y_proba, best_match_intensities
            )
            results.update(patient_results)
        
        logger.info("\nEvaluation completed")
        logger.info(f"   Accuracy: {results['accuracy']:.4f}")
        logger.info(f"   Precision: {results['precision']:.4f}")
        logger.info(f"   Recall: {results['recall']:.4f}")
        logger.info(f"   F1-Score: {results['f1']:.4f}")
        
        return results
    
    def _compute_patient_thresholds(
        self,
        test_loader: DataLoader,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        best_match_intensities: Optional[np.ndarray]
    ) -> Dict:
        """
        REQUIRED: Compute per-patient hearing thresholds and 11x11 matrix.
        
        Returns:
            Dict with:
            - patient_thresholds: per-patient thresholds
            - threshold_matrix_11x11: 11x11 matrix (true vs predicted thresholds, last index = "No V")
            - threshold_accuracy_10db: threshold accuracy with +-10 dB tolerance
        """
        logger.info("\n[Computing patient thresholds...]")
        logger.info(f"Test set: {len(y_pred)} predictions for {len(test_loader.samples)} patients")
        
        patient_ids = []
        true_thresholds = []
        pred_thresholds = []
        y_true_patient = []
        y_pred_patient = []
        
        idx = 0
        for i, sample in enumerate(test_loader.samples):
            valid_paths = {k: p for k, p in sample.image_paths.items() if p is not None}
            
            if not valid_paths:
                continue
            
            detected_intensities = []
            
            for intensity_level, _img_path in valid_paths.items():
                if idx >= len(y_pred):
                    logger.warning(f"Patient {i+1}: Missing prediction for idx={idx} (y_pred has only {len(y_pred)} elements)")
                    logger.warning(f"   Patient has {len(valid_paths)} intensity levels, but predictions are missing!")
                    break
                
                prediction = y_pred[idx]
                wave_v_detected = (prediction == 1)
                
                if wave_v_detected:
                    detected_intensities.append(intensity_level)
                
                idx += 1
            
            true_wave_v_intensities = [
                lvl for lvl in self.config.intensities
                if sample.has_wave_v.get(lvl, False)
            ]
            
            has_wave_v_true = len(true_wave_v_intensities) > 0
            
            if true_wave_v_intensities:
                true_threshold = min(true_wave_v_intensities)
                if len(true_wave_v_intensities) == 1:
                    logger.debug(f"Patient {i+1}: Wave V only at {true_threshold} dB - possible boundary case")
            else:
                true_threshold = 100  # "No V" - no Wave V at any intensity
                logger.debug(f"Patient {i+1}: No Wave V at any intensity")
            
            if detected_intensities:
                pred_threshold = min(detected_intensities)
                has_wave_v_pred = True
                if len(detected_intensities) == 1:
                    logger.debug(f"Patient {i+1}: Model detected Wave V only at {pred_threshold} dB")
            else:
                pred_threshold = 100  # Model did not detect Wave V
                has_wave_v_pred = False
                logger.debug(f"Patient {i+1}: Model did not detect Wave V at any intensity")
            
            patient_ids.append(f"Patient_{i+1}")
            true_thresholds.append(true_threshold)
            pred_thresholds.append(pred_threshold)
            y_true_patient.append(1 if has_wave_v_true else 0)
            y_pred_patient.append(1 if has_wave_v_pred else 0)
            
            diff = abs(true_threshold - pred_threshold)
            if diff <= 10:
                logger.debug(f"Patient {i+1}: Threshold OK (true={true_threshold}, pred={pred_threshold}, diff={diff})")
            else:
                logger.debug(f"Patient {i+1}: Threshold mismatch (true={true_threshold}, pred={pred_threshold}, diff={diff})")
        
        threshold_matrix = self._create_threshold_matrix_11x11(
            true_thresholds, pred_thresholds
        )
        
        accuracy_within_10db = self._compute_threshold_accuracy(
            true_thresholds, pred_thresholds, tolerance_db=10
        )
        
        return {
            'patient_ids': patient_ids,
            'true_thresholds': np.array(true_thresholds),
            'pred_thresholds': np.array(pred_thresholds),
            'y_true_patient': np.array(y_true_patient),
            'y_pred_patient': np.array(y_pred_patient),
            'threshold_matrix_11x11': threshold_matrix,
            'threshold_accuracy_10db': accuracy_within_10db
        }
    
    def _create_threshold_matrix_11x11(
        self,
        true_thresholds: List[int],
        pred_thresholds: List[int]
    ) -> np.ndarray:
        """
        REQUIRED: 11x11 true-vs-predicted threshold matrix.
        
        Rows/Columns:
        - 0-9: Intensities 0, 10, 20, ..., 90 dB
        - 10: "No V" - no Wave V (threshold = 100 or higher)
        
        Returns:
            matrix: (11, 11) numpy array
        """
        intensity_to_idx = {intensity: i for i, intensity in enumerate(range(0, 100, 10))}
        intensity_to_idx[100] = 10  # 100 and above = "No V" (last index)
        
        matrix = np.zeros((11, 11), dtype=np.int32)
        
        for true_th, pred_th in zip(true_thresholds, pred_thresholds):
            true_idx = intensity_to_idx.get(true_th, 10)
            pred_idx = intensity_to_idx.get(pred_th, 10)
            matrix[true_idx, pred_idx] += 1
        
        return matrix
    
    def _compute_threshold_accuracy(
        self,
        true_thresholds: List[int],
        pred_thresholds: List[int],
        tolerance_db: int = 10
    ) -> float:
        """
        Computes threshold accuracy with +-tolerance_db tolerance.
        
        Args:
            true_thresholds: True hearing thresholds
            pred_thresholds: Predicted thresholds
            tolerance_db: Error tolerance in dB (default 10)
        
        Returns:
            Percentage of patients within tolerance
        """
        if len(true_thresholds) == 0:
            return 0.0
        
        correct = 0
        for true_th, pred_th in zip(true_thresholds, pred_thresholds):
            if true_th >= 100 and pred_th >= 100:
                correct += 1
            elif abs(true_th - pred_th) <= tolerance_db:
                correct += 1
        
        return 100.0 * correct / len(true_thresholds)
    
    def generate_report(
        self,
        evaluation_results: Dict,
        output_dir: Optional[Path] = None,
        timestamp: Optional[str] = None
    ):
        """
        Generate the full report with all required outputs:
        - Binary Wave V classification
        - Per-patient hearing thresholds
        - 10x10 threshold matrix
        - Percentage of templates influencing decisions
        """
        if output_dir is None:
            output_dir = self.config.outputs_dir / "reports"
        
        output_dir.mkdir(exist_ok=True, parents=True)
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        wavelet_name = self.config.wavelets_dir.name if hasattr(self.config, 'wavelets_dir') else 'optimized'
        report_path = output_dir / f"{wavelet_name}_{timestamp}.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("OPTIMIZED PIPELINE - EVALUATION REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Wavelet: {wavelet_name}\n\n")
            
            f.write("CLASSIFICATION METRICS (BINARY - WAVE V):\n")
            f.write("-" * 80 + "\n")
            f.write(f"Accuracy:  {evaluation_results['accuracy']:.4f}\n")
            f.write(f"Precision: {evaluation_results['precision']:.4f}\n")
            f.write(f"Recall:    {evaluation_results['recall']:.4f}\n")
            f.write(f"F1-Score:  {evaluation_results['f1']:.4f}\n")
            if evaluation_results.get('roc_auc'):
                f.write(f"ROC-AUC:   {evaluation_results['roc_auc']:.4f}\n")
            f.write("\n")
            
            f.write("PERFORMANCE METRICS:\n")
            f.write("-" * 80 + "\n")
            if 'extraction_time' in evaluation_results:
                f.write(f"Feature extraction time: {evaluation_results['extraction_time']:.2f}s\n")
            if 'prediction_time' in evaluation_results:
                f.write(f"Prediction time:         {evaluation_results['prediction_time']:.2f}s\n")
            if 'extraction_time' in evaluation_results and 'prediction_time' in evaluation_results:
                total_time = evaluation_results['extraction_time'] + evaluation_results['prediction_time']
                f.write(f"Total evaluation time:   {total_time:.2f}s\n")
            f.write("\n")
            
            cm = evaluation_results['confusion_matrix']
            f.write("CONFUSION MATRIX:\n")
            f.write("-" * 80 + "\n")
            f.write(f"                Predicted\n")
            f.write(f"                No V    V\n")
            f.write(f"Actual No V   {cm[0,0]:5d} {cm[0,1]:5d}\n")
            f.write(f"       V      {cm[1,0]:5d} {cm[1,1]:5d}\n\n")
            
            if 'best_match_distribution' in evaluation_results:
                f.write("% OF TEMPLATES INFLUENCING DECISIONS (all intensities):\n")
                f.write("-" * 80 + "\n")
                f.write("Intensity | Count | Percentage\n")
                f.write("-" * 80 + "\n")
                
                total_count = sum(data['count'] for data in evaluation_results['best_match_distribution'].values())
                for intensity in sorted(evaluation_results['best_match_distribution'].keys()):
                    data = evaluation_results['best_match_distribution'][intensity]
                    f.write(f"{intensity:3d} dB    | {data['count']:6d} | {data['percentage']:6.2f}%\n")
                f.write("-" * 80 + "\n")
                f.write(f"TOTAL:    | {total_count:6d} | 100.00%\n")
                f.write("\n")
            
            if 'threshold_matrix_11x11' in evaluation_results:
                matrix = evaluation_results['threshold_matrix_11x11']
                f.write("HEARING THRESHOLD MATRIX 11x11:\n")
                f.write("-" * 90 + "\n")
                f.write("Rows: True threshold (0-90 dB + No V)\n")
                f.write("Cols: Predicted threshold (0-90 dB + No V)\n\n")
                
                f.write("True\\Pred |")
                for i in range(10):
                    f.write(f" {i*10:3d} |")
                f.write("  NoV |\n")  # No V as the last column
                f.write("-" * 90 + "\n")
                
                for i in range(10):
                    f.write(f"   {i*10:3d} dB |")
                    for j in range(11):
                        f.write(f" {matrix[i,j]:3d} |")
                    f.write("\n")
                
                f.write("      NoV |")
                for j in range(11):
                    f.write(f" {matrix[10,j]:3d} |")
                f.write("\n")
                f.write("\n")
                
                if 'threshold_accuracy_10db' in evaluation_results:
                    acc = evaluation_results['threshold_accuracy_10db']
                    f.write(f"Threshold accuracy (+-10 dB): {acc:.2f}%\n\n")
                f.write("\n")
            
            if 'patient_ids' in evaluation_results:
                f.write("HEARING THRESHOLDS PER PATIENT:\n")
                f.write("-" * 80 + "\n")
                f.write("Patient        | True | Pred | V_true | V_pred\n")
                f.write("-" * 80 + "\n")
                
                for pid, true_th, pred_th, y_t, y_p in zip(
                    evaluation_results['patient_ids'],
                    evaluation_results['true_thresholds'],
                    evaluation_results['pred_thresholds'],
                    evaluation_results['y_true_patient'],
                    evaluation_results['y_pred_patient']
                ):
                    f.write(f"{pid:14s} | {true_th:4d} | {pred_th:4d} | {y_t:6d} | {y_p:6d}\n")
        
        logger.info(f"Report saved to {report_path}")
        return report_path
