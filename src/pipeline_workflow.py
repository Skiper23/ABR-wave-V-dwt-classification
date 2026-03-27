"""Core workflow utilities for Wave V classification pipeline.

This module is imported by run_pipeline.py and batch processors.
"""
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Counter, List, Tuple, Dict
import sys
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.config_manager import ProjectConfig, set_config
from src.utils.logging_utils import setup_logger, get_logger
from src.utils.results_logger import ResultsLogger
from src.data.data_loader import DataLoader
from src.models.svm_classifier import SVMBinaryClassifier
from src.features.similarity_features import SimilarityFeatureExtractor
from src.visualization.visualizer import ResultVisualizer, create_metadata_from_results

logger = get_logger(__name__)


def prepare_dataset_for_training(
    data_loader: DataLoader,
    logger = None
) -> Tuple[List[np.ndarray], List[int], List[dict]]:
    """
    Prepare image/label/metadata arrays for binary classifier training.
    
    Args:
        data_loader: loaded dataset
    
    Returns:
        (images, labels, metadata)
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    images = []
    labels = []
    metadata = []
    
    logger.info("Preparing training dataset...")
    
    all_pairs = data_loader.get_all_image_label_pairs()
    
    total_pairs = len(all_pairs)
    logger.info(f"Found {total_pairs} image-label pairs")
    
    logger.info("Loading images in parallel (8 threads)...")
    
    def load_single(idx_pair):
        idx, (img_path, intensity, has_wave_v) = idx_pair
        try:
            img = data_loader.load_image(img_path)
            return (idx, img, 1 if has_wave_v else 0, {
                'image_path': str(img_path),
                'intensity': intensity,
                'has_wave_v': has_wave_v
            })
        except Exception as e:
            logger.warning(f"Failed to load {img_path}: {e}")
            return None
    
    import multiprocessing as mp
    results = []
    max_workers = max(1, (mp.cpu_count() or 1) - 4)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(load_single, (idx, pair))
            for idx, pair in enumerate(all_pairs, 1)
        ]
        
        with tqdm(total=total_pairs, desc="Loading images", unit="img") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    results.append(result)
                pbar.update(1)
    
    results.sort(key=lambda x: x[0])
    images = [r[1] for r in results]
    labels = [r[2] for r in results]
    metadata = [r[3] for r in results]
    stimulus_counts = Counter(
        Path(meta['image_path']).stem.split("_")[3]
        for _, _, _, meta in results
    )
    
    logger.info(f"Loaded {len(images)}/{total_pairs} samples")
    logger.info(f"Class counts: {np.bincount(labels)}")
    logger.info(f"  - Wave V present: {np.sum(labels)}")
    logger.info(f"  - No Wave V: {len(labels) - np.sum(labels)}")
    logger.info(f"Stimulus distribution: {stimulus_counts}")
    
    return images, labels, metadata


def train_classifier(
    data_loader: DataLoader,
    config,
    timestamp: str,
    optimize_hyperparams: bool = False,  # Grid Search disabled - using config.yaml
    logger = None,
    preloaded_images: List[np.ndarray] = None,
    preloaded_labels: List[int] = None
) -> SVMBinaryClassifier:

    if logger is None:
        logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING PHASE")
    logger.info("=" * 70)
    
    if preloaded_images is not None and preloaded_labels is not None:
        logger.info("Using cached training data")
        images = preloaded_images
        labels = preloaded_labels
        metadata = []
    else:
        logger.info("Loading training data...")
        images, labels, metadata = prepare_dataset_for_training(data_loader, logger=logger)
    
    classifier = SVMBinaryClassifier(config)
    
    classifier.train(images, labels, optimize_hyperparams)
    
    model_path = config.models_dir / f"wave_v_classifier_{timestamp}.pkl"
    classifier.save_model(model_path)
    
    return classifier


def collect_predictions_and_generate_reports(
    classifier: SVMBinaryClassifier,
    data_loader: DataLoader,
    config,
    logger=None
) -> Dict:
    """Collect predictions live and generate reports (TXT + plots) in one pass.
    
    Returns:
        Dict with results: y_true_images, y_pred_images, y_true_patient, y_pred_patient, etc.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 70)
    logger.info("COLLECTING PREDICTIONS AND GENERATING REPORTS")
    logger.info("=" * 70)
    
    results_logger = ResultsLogger(config.outputs_dir / "reports")
    
    patient_ids = []
    y_true_patient = []
    y_pred_patient = []
    y_proba_patient = []
    true_thresholds = []
    pred_thresholds = []
    
    y_true_images = []
    y_pred_images = []
    
    from collections import defaultdict, Counter
    
    intensity_v_detected_count = Counter()  
    intensity_v_true_count = Counter()      # How often intensity X had true Wave V
    intensity_predictions = defaultdict(lambda: {'true_pos': 0, 'false_pos': 0, 'true_neg': 0, 'false_neg': 0})
    
    threshold_intensity_distribution = Counter()  # Decision-threshold distribution
    
    best_match_intensity_counter = Counter()  # Most similar template overall
    best_match_when_v_detected = Counter()    # Best template when V was detected
    best_match_when_v_true = Counter()        # Best template when V was truly present
    
    total_samples = len(data_loader.samples)
    logger.info(f"Processing {total_samples} samples...")
    
    for i, sample in enumerate(data_loader.samples):
        if (i + 1) % 10 == 0:
            logger.info(f"Progress: {i+1}/{total_samples}")
        
        valid_paths = {k: p for k, p in sample.image_paths.items() if p is not None}
        
        if not valid_paths:
            continue
        
        detected_intensities = []
        max_probability = 0.0
        
        for intensity_level, img_path in valid_paths.items():
            try:
                img = data_loader.load_image(img_path)
                if img is None:
                    continue
                
                prediction = classifier.predict(img)
                wave_v_detected = prediction.get("wave_v_present", False)
                probability = prediction.get("probability", 0.0)
                best_match_intensity = prediction.get("best_match_intensity")
                
                max_probability = max(max_probability, probability)
                
                if wave_v_detected:
                    detected_intensities.append(intensity_level)
                    intensity_v_detected_count[intensity_level] += 1
                
                has_wave_v_true = sample.has_wave_v.get(intensity_level, False)
                
                if best_match_intensity is not None:
                    best_match_intensity_counter[best_match_intensity] += 1
                    
                    if wave_v_detected:
                        best_match_when_v_detected[best_match_intensity] += 1
                    
                    if has_wave_v_true:
                        best_match_when_v_true[best_match_intensity] += 1
                
                if has_wave_v_true:
                    intensity_v_true_count[intensity_level] += 1
                
                if has_wave_v_true and wave_v_detected:
                    intensity_predictions[intensity_level]['true_pos'] += 1
                elif not has_wave_v_true and wave_v_detected:
                    intensity_predictions[intensity_level]['false_pos'] += 1
                elif has_wave_v_true and not wave_v_detected:
                    intensity_predictions[intensity_level]['false_neg'] += 1
                else:
                    intensity_predictions[intensity_level]['true_neg'] += 1
                
                y_true_images.append(1 if has_wave_v_true else 0)
                y_pred_images.append(1 if wave_v_detected else 0)

                logger.debug(f"Patient {i+1} | {intensity_level} dB | V_true: {has_wave_v_true} | V_pred: {wave_v_detected} | Prob: {probability:.3f}")
                
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                continue

        true_wave_v_intensities = [
            lvl for lvl in config.intensities 
            if sample.has_wave_v.get(lvl, False)
        ]
        
        has_wave_v_true = len(true_wave_v_intensities) > 0
        
        if true_wave_v_intensities:
            true_threshold = min(true_wave_v_intensities)
        else:
            true_threshold = 100

        if detected_intensities:
            pred_threshold = min(detected_intensities)
            has_wave_v_pred = True
            threshold_intensity_distribution[pred_threshold] += 1
        else:
            pred_threshold = 100
            has_wave_v_pred = False
        
        patient_ids.append(f"Patient_{i+1}")
        y_true_patient.append(1 if has_wave_v_true else 0)
        y_pred_patient.append(1 if has_wave_v_pred else 0)
        y_proba_patient.append(max_probability)
        true_thresholds.append(true_threshold)
        pred_thresholds.append(pred_threshold)
        
        logger.info(f"Patient {i+1:3d} | "
                   f"V_true: {has_wave_v_true} V_pred: {has_wave_v_pred} | "
               f"True thr: {true_threshold:3d} dB | "
               f"Pred thr: {pred_threshold:3d} dB")
    
    y_true_patient = np.array(y_true_patient)
    y_pred_patient = np.array(y_pred_patient)
    y_proba_patient = np.array(y_proba_patient)
    true_thresholds = np.array(true_thresholds)
    pred_thresholds = np.array(pred_thresholds)
    y_true_images = np.array(y_true_images)
    y_pred_images = np.array(y_pred_images)
    
    logger.info("\nCollected results:")
    logger.info(f"  PER PATIENT ({len(patient_ids)} patients):")
    logger.info(f"    - Patients with Wave V: {sum(y_true_patient)}")
    logger.info(f"    - Classifier detected Wave V: {sum(y_pred_patient)}")
    logger.info(f"  PER IMAGE ({len(y_true_images)} images):")
    logger.info(f"    - Images with Wave V: {sum(y_true_images)}")
    logger.info(f"    - Classifier detected Wave V: {sum(y_pred_images)}")
    
    logger.info(f"\n" + "=" * 70)
    logger.info("INTENSITY STATISTICS INFLUENCING WAVE V DETECTION")
    logger.info("=" * 70)
    
    logger.info("\nDECISION THRESHOLD DISTRIBUTION (lowest detected V per patient):")
    if threshold_intensity_distribution:
        total_decisions = sum(threshold_intensity_distribution.values())
        for intensity in sorted(threshold_intensity_distribution.keys()):
            count = threshold_intensity_distribution[intensity]
            percentage = (count / total_decisions) * 100
            logger.info(f"  {intensity:3d} dB: {count:4d} patients ({percentage:5.1f}%) {'█' * int(percentage / 2)}")
        
        most_common_threshold = threshold_intensity_distribution.most_common(1)[0]
        logger.info(f"\n  Most common decision threshold: {most_common_threshold[0]} dB ({most_common_threshold[1]} patients)")
    else:
        logger.info("  No data (no patient had detected V)")
    
    logger.info("\nPER-INTENSITY STATISTICS:")
    logger.info(f"{'Intensity':>10} | {'V_det':>7} | {'V_true':>9} | {'TP':>5} | {'FP':>5} | {'FN':>5} | {'TN':>5} | {'Accuracy':>8}")
    logger.info("-" * 80)
    
    for intensity in sorted(config.intensities):
        v_detected = intensity_v_detected_count.get(intensity, 0)
        v_true = intensity_v_true_count.get(intensity, 0)
        stats = intensity_predictions[intensity]
        tp = stats['true_pos']
        fp = stats['false_pos']
        fn = stats['false_neg']
        tn = stats['true_neg']
        
        total = tp + fp + fn + tn
        accuracy = ((tp + tn) / total * 100) if total > 0 else 0
        
        logger.info(f"{intensity:>10} dB | {v_detected:>7} | {v_true:>9} | {tp:>5} | {fp:>5} | {fn:>5} | {tn:>5} | {accuracy:>7.1f}%")
    
    logger.info("\nFULL TABLE: CLASSIFICATION + BEST TEMPLATES")
    logger.info(f"{'Int.':>5} | {'V_det':>6} | {'V_true':>7} | {'Acc':>6} | {'BestMatch':>10} | {'when V_det':>10} | {'when V_true':>11}")
    logger.info(f"{'[dB]':>5} | {'[cnt]':>6} | {'[cnt]':>7} | {'[%]':>6} | {'(overall)':>10} | {'[cnt]':>10} | {'[cnt]':>11}")
    logger.info("-" * 90)
    
    for intensity in sorted(config.intensities):
        v_detected = intensity_v_detected_count.get(intensity, 0)
        v_true = intensity_v_true_count.get(intensity, 0)
        stats = intensity_predictions[intensity]
        tp, fp, fn, tn = stats['true_pos'], stats['false_pos'], stats['false_neg'], stats['true_neg']
        total = tp + fp + fn + tn
        accuracy = ((tp + tn) / total * 100) if total > 0 else 0
        
        best_match_overall = best_match_intensity_counter.get(intensity, 0)
        best_match_v_det = best_match_when_v_detected.get(intensity, 0)
        best_match_v_true = best_match_when_v_true.get(intensity, 0)
        
        logger.info(
            f"{intensity:>5} | {v_detected:>6} | {v_true:>7} | {accuracy:>5.1f}% | "
            f"{best_match_overall:>10} | {best_match_v_det:>10} | {best_match_v_true:>11}"
        )
    
    logger.info("-" * 90)
    logger.info(f"{'TOTAL':>5} | {sum(intensity_v_detected_count.values()):>6} | "
                f"{sum(intensity_v_true_count.values()):>7} | {'':>6} | "
                f"{sum(best_match_intensity_counter.values()):>10} | "
                f"{sum(best_match_when_v_detected.values()):>10} | "
                f"{sum(best_match_when_v_true.values()):>11}")
    
    logger.info("\nTOP 3 INTENSITIES MOST FREQUENTLY DETECTING WAVE V:")
    top_3_detections = intensity_v_detected_count.most_common(3)
    for rank, (intensity, count) in enumerate(top_3_detections, 1):
        logger.info(f"  {rank}. {intensity:3d} dB: {count:4d} detections")
    
    logger.info("\nTOP 3 INTENSITIES WITH HIGHEST ACCURACY:")
    intensity_accuracies = []
    for intensity in config.intensities:
        stats = intensity_predictions[intensity]
        tp, fp, fn, tn = stats['true_pos'], stats['false_pos'], stats['false_neg'], stats['true_neg']
        total = tp + fp + fn + tn
        if total > 0:
            accuracy = (tp + tn) / total
            intensity_accuracies.append((intensity, accuracy, total))
    
    intensity_accuracies.sort(key=lambda x: x[1], reverse=True)
    for rank, (intensity, accuracy, total) in enumerate(intensity_accuracies[:3], 1):
        logger.info(f"  {rank}. {intensity:3d} dB: {accuracy:.1%} (n={total})")
    
    logger.info("\nMOST FREQUENTLY BEST-MATCHED TEMPLATES (by correlation):")
    if best_match_intensity_counter:
        total_matches = sum(best_match_intensity_counter.values())
        logger.info(f"  Total predictions: {total_matches}")
        
        top_5_matches = best_match_intensity_counter.most_common(5)
        for rank, (intensity, count) in enumerate(top_5_matches, 1):
            percentage = (count / total_matches) * 100
            logger.info(f"  {rank}. {intensity:3d} dB: {count:4d} times ({percentage:5.1f}%) {'█' * int(percentage / 2)}")
        
        logger.info(f"\n  Most frequently matched template: {top_5_matches[0][0]} dB ({top_5_matches[0][1]} times)")
    
    logger.info("\nBEST-MATCHED TEMPLATES WHEN V WAS DETECTED:")
    if best_match_when_v_detected:
        total_v_detected = sum(best_match_when_v_detected.values())
        top_3_v_detected = best_match_when_v_detected.most_common(3)
        for rank, (intensity, count) in enumerate(top_3_v_detected, 1):
            percentage = (count / total_v_detected) * 100
            logger.info(f"  {rank}. {intensity:3d} dB: {count:4d} times ({percentage:5.1f}%)")
    else:
        logger.info("  No data")
    
    logger.info("\nBEST-MATCHED TEMPLATES WHEN V WAS TRUE:")
    if best_match_when_v_true:
        total_v_true = sum(best_match_when_v_true.values())
        top_3_v_true = best_match_when_v_true.most_common(3)
        for rank, (intensity, count) in enumerate(top_3_v_true, 1):
            percentage = (count / total_v_true) * 100
            logger.info(f"  {rank}. {intensity:3d} dB: {count:4d} times ({percentage:5.1f}%)")
    else:
        logger.info("  No data")
    
    logger.info("=" * 70 + "\n")
    
    
    visualization_enabled = getattr(config, 'visualization_enable', True)
    
    if visualization_enabled:
        logger.info("\nGenerating visualizations...")
        create_comprehensive_evaluation_report_with_data(
            classifier, data_loader, config,
            patient_ids, y_true_patient, y_pred_patient, y_proba_patient,
            true_thresholds, pred_thresholds, y_true_images, y_pred_images,
            logger=logger
        )
    else:
        logger.info("\nSkipping visualizations (visualization.enable=false in config.yaml)")
    
    logger.info("\nSaving TXT report...")
    
    if classifier.svm_classifier is not None:
        svm_params = {
            'C': classifier.svm_classifier.C if hasattr(classifier.svm_classifier, 'C') else 'N/A',
            'gamma': classifier.svm_classifier.gamma if hasattr(classifier.svm_classifier, 'gamma') else 'N/A',
            'kernel': classifier.svm_classifier.kernel if hasattr(classifier.svm_classifier, 'kernel') else 'N/A',
            'class_weight': str(classifier.svm_classifier.class_weight) if hasattr(classifier.svm_classifier, 'class_weight') else 'N/A'
        }
    else:
        svm_params = {'C': 'N/A', 'gamma': 'N/A', 'kernel': 'N/A', 'class_weight': 'N/A'}
    
    wavelets_folder = str(config.wavelets_dir)
    
    images_accuracy = accuracy_score(y_true_images, y_pred_images)
    images_correct = np.sum(y_true_images == y_pred_images)
    patient_accuracy = accuracy_score(y_true_patient, y_pred_patient)
    
    additional_info = {
        'Number of patients': len(patient_ids),
        'Number of images (traces)': len(y_true_images),
        'Binary classification per image': f"{images_correct}/{len(y_true_images)} = {images_accuracy:.2%}",
        'Binary classification per patient': f"{int(np.sum(y_true_patient == y_pred_patient))}/{len(patient_ids)} = {patient_accuracy:.2%}",
        'Images with Wave V (ground truth)': int(np.sum(y_true_images)),
        'Images with Wave V (prediction)': int(np.sum(y_pred_images)),
        'Patients with Wave V (ground truth)': int(np.sum(y_true_patient)),
        'Patients with Wave V (prediction)': int(np.sum(y_pred_patient)),
        '': '',
        'INTENSITY STATISTICS': '',
        'Most common decision threshold': f"{threshold_intensity_distribution.most_common(1)[0][0]} dB ({threshold_intensity_distribution.most_common(1)[0][1]} patients)" if threshold_intensity_distribution else 'N/A',
        'Top 3 intensities detecting V': ', '.join([f"{i} dB ({c}x)" for i, c in intensity_v_detected_count.most_common(3)]) if intensity_v_detected_count else 'N/A',
        ' ': '',
        'BEST MATCHED TEMPLATES': '',
        'Most frequently matched template': f"{best_match_intensity_counter.most_common(1)[0][0]} dB ({best_match_intensity_counter.most_common(1)[0][1]}x)" if best_match_intensity_counter else 'N/A',
        'Top 3 templates (overall)': ', '.join([f"{i} dB ({c}x)" for i, c in best_match_intensity_counter.most_common(3)]) if best_match_intensity_counter else 'N/A',
        'Top 3 templates when V detected': ', '.join([f"{i} dB ({c}x)" for i, c in best_match_when_v_detected.most_common(3)]) if best_match_when_v_detected else 'N/A',
        'Top 3 templates when V true': ', '.join([f"{i} dB ({c}x)" for i, c in best_match_when_v_true.most_common(3)]) if best_match_when_v_true else 'N/A'
    }
    
    additional_info['  '] = ''
    additional_info['DETAILED PER-INTENSITY STATISTICS'] = ''
    
    for intensity in sorted(config.intensities):
        stats = intensity_predictions[intensity]
        tp, fp, fn, tn = stats['true_pos'], stats['false_pos'], stats['false_neg'], stats['true_neg']
        total = tp + fp + fn + tn
        
        v_detected = intensity_v_detected_count.get(intensity, 0)
        v_true = intensity_v_true_count.get(intensity, 0)
        best_match_overall = best_match_intensity_counter.get(intensity, 0)
        best_match_v_det = best_match_when_v_detected.get(intensity, 0)
        best_match_v_true = best_match_when_v_true.get(intensity, 0)
        
        if total > 0:
            accuracy = (tp + tn) / total * 100
            additional_info[f'  {intensity:3d} dB'] = (
                f"Acc={accuracy:.1f}% | TP={tp} FP={fp} FN={fn} TN={tn} | "
                f"V_det={v_detected} V_true={v_true} | "
                f"BestMatch: {best_match_overall} (V_det:{best_match_v_det}, V_true:{best_match_v_true})"
            )
    
    report_path = results_logger.log_experiment_results(
        y_true=y_true_images,
        y_pred=y_pred_images,
        y_true_intensity=true_thresholds,
        y_pred_intensity=pred_thresholds,
        svm_params=svm_params,
        wavelets_folder=wavelets_folder,
        experiment_name="evaluation",
        additional_info=additional_info
    )
    
    logger.info(f"TXT report saved: {report_path}")
    logger.info(f"Reports available in: {config.outputs_dir / 'reports'}")
    
    return {
        'y_true_images': y_true_images,
        'y_pred_images': y_pred_images,
        'y_true_patient': y_true_patient,
        'y_pred_patient': y_pred_patient,
        'y_proba_patient': y_proba_patient,
        'true_thresholds': true_thresholds,
        'pred_thresholds': pred_thresholds,
        'svm_params': svm_params,
        'intensity_v_detected_count': dict(intensity_v_detected_count),
        'intensity_v_true_count': dict(intensity_v_true_count),
        'intensity_predictions': {k: dict(v) for k, v in intensity_predictions.items()},
        'threshold_intensity_distribution': dict(threshold_intensity_distribution),
        'best_match_intensity_counter': dict(best_match_intensity_counter),
        'best_match_when_v_detected': dict(best_match_when_v_detected),
        'best_match_when_v_true': dict(best_match_when_v_true)
    }

def create_comprehensive_evaluation_report_with_data(
    classifier: SVMBinaryClassifier,
    data_loader: DataLoader,
    config,
    patient_ids: List,
    y_true_patient: np.ndarray,
    y_pred_patient: np.ndarray,
    y_proba_patient: np.ndarray,
    true_thresholds: np.ndarray,
    pred_thresholds: np.ndarray,
    y_true_images: np.ndarray,
    y_pred_images: np.ndarray,
    logger=None
):
    """Create a complete report with all visualizations using collected data."""
    if logger is None:
        logger = logging.getLogger(__name__)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    logger.info("\n" + "=" * 70)
    logger.info("GENERATING COMPLETE EVALUATION REPORT")
    logger.info("=" * 70)
    
    accuracy = accuracy_score(y_true_patient, y_pred_patient)
    precision = precision_score(y_true_patient, y_pred_patient, zero_division=0)
    recall = recall_score(y_true_patient, y_pred_patient, zero_division=0)
    f1 = f1_score(y_true_patient, y_pred_patient, zero_division=0)
    
    cm_binary = confusion_matrix(y_true_patient, y_pred_patient)
    if cm_binary.shape == (2, 2):
        tn, fp, fn, tp = cm_binary.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        sensitivity = 0
        specificity = 0
    
    from sklearn.metrics import roc_auc_score
    import numpy as np
    if len(np.unique(y_true_patient)) >= 2:
        try:
            roc_auc = roc_auc_score(y_true_patient, y_proba_patient)
        except Exception as e:
            logger.warning(f"Cannot compute ROC AUC: {e}")
            roc_auc = 0.0
    else:
        logger.warning("ROC AUC: only one class in data - setting 0.0")
        roc_auc = 0.0
    
    results = {
        'y_test': y_true_patient,
        'y_pred': y_pred_patient,
        'y_proba': y_proba_patient,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'roc_auc': roc_auc,
        'confusion_matrix': cm_binary
    }
    
    logger.info("\n=== BINARY CLASSIFICATION METRICS (PER PATIENT) ===")
    logger.info(f"Accuracy:     {accuracy:.4f}")
    logger.info(f"Precision:    {precision:.4f}")
    logger.info(f"Recall:       {recall:.4f}")
    logger.info(f"F1-Score:     {f1:.4f}")
    logger.info(f"Sensitivity:  {sensitivity:.4f}")
    logger.info(f"Specificity:  {specificity:.4f}")
    logger.info(f"ROC-AUC:      {roc_auc:.4f}")
    
    metadata = create_metadata_from_results(
        image_names=patient_ids,
        y_true=y_true_patient,
        y_pred=y_pred_patient,
        true_intensities=true_thresholds,
        pred_intensities=pred_thresholds
    )
    
    visualizer = ResultVisualizer(config)
    report_dir = config.visualizations_dir / f"comprehensive_report_{timestamp}"
    
    visualizer.create_comprehensive_report(
        results=results,
        metadata=metadata,
        save_dir=report_dir
    )
    
    logger.info(f"\nComplete report generated: {report_dir}")
    logger.info("\nGenerated files:")
    logger.info(f"  • confusion_matrix_binary.png - overall 2×2 confusion matrix")
    logger.info(f"  • confusion_matrices_per_intensity.png - 10 per-intensity matrices")
    logger.info("  • intensity_error_matrix_10x10.png - 10×10 error matrix")
    logger.info(f"  • error_distribution.png - prediction error distribution")
    logger.info(f"  • roc_curve.png - ROC curve")
    logger.info(f"  • metrics_report.txt - detailed text metrics")
    logger.info(f"  • detailed_results.csv - all results for further analysis")

def test_classifier_on_samples(
    classifier: SVMBinaryClassifier,
    data_loader: DataLoader,
    num_samples: int = 5
):
    """Test classifier on random samples with visualization."""
    logger.info("\n" + "=" * 70)
    logger.info("TESTING ON EXAMPLE SAMPLES")
    logger.info("=" * 70)

    visualizer = ResultVisualizer(config)
    feature_extractor = SimilarityFeatureExtractor(config)

    test_samples = random.sample(
        data_loader.samples, 
        min(num_samples, len(data_loader.samples))
    )

    for i, sample in enumerate(test_samples):
        logger.info(f"\n{'-' * 25} Sample {i+1}/{len(test_samples)} {'-' * 25}")

        valid_paths = {k: p for k, p in sample.image_paths.items() if p is not None}

        if not valid_paths:
            logger.warning(f"Sample {i+1} has no images.")
            continue

        for img_idx, img_path in valid_paths.items():
            try:
                img = data_loader.load_image(img_path)
                if img is None:
                    continue

                prediction = classifier.predict(img)
                correlations_result = feature_extractor.get_best_matching_intensity(img)

                wave_v = prediction.get("wave_v_present", None)
                prob = prediction.get("probability", 0.0)
                
                logger.info(f"[{img_idx} dB] Wave V: {wave_v}, Prob: {prob:.3f}")

                vis_path = config.visualizations_dir / f"sample_{i+1}_intensity_{img_idx}_{timestamp}.png"
                visualizer.plot_prediction_example(
                    img,
                    prediction,
                    correlations_result.get("all_correlations", {}),
                    save_path=vis_path,
                    intensity=img_idx,
                    has_wave_v=sample.has_wave_v.get(img_idx, None)
                )

            except Exception as e:
                logger.error(f"Error: {e}")
                continue

def load_data_phase(config, split="train", use_csv=True):
    """
    PHASE 1: Data loading
    
    Args:
        config: project configuration
        split: "train" or "test"
        use_csv: whether to use CSV
    
    Returns:
        (data_loader, stats) - loader with loaded data and statistics
    """
    logger.info("\n" + "=" * 70)
    logger.info(f"PHASE 1: DATA LOADING ({split.upper()})")
    logger.info("=" * 70)
    
    data_loader = DataLoader(config, split=split)
    
    try:
        data_loader.load_data(use_csv=use_csv)
        if len(data_loader.samples) == 0:
            logger.warning("CSV is empty or has no records, trying filesystem...")
            data_loader.load_data(use_csv=False)
    except Exception as e:
        logger.warning(f"CSV loading error: {e}, trying filesystem...")
        data_loader.load_data(use_csv=False)
    
    if len(data_loader.samples) == 0:
        logger.error(f"No data found for split={split}!")
        return None, None
    
    stats = data_loader.get_dataset_statistics()
    
    all_pairs = data_loader.get_all_image_label_pairs()
    
    logger.info(f"\nDataset statistics ({split}):")
    logger.info(f"  Number of patients (samples): {stats['total_patients']}")
    logger.info(f"  Number of image-label pairs: {len(all_pairs)}")
    logger.info(f"  Wave V present: {stats['total_wave_v_present']}")
    logger.info(f"  Wave V absent: {stats['total_wave_v_absent']}")
    logger.info(f"  Number of stimuli: {stats['stimulus_counts']}")

    logger.info(stats)
    return data_loader, stats


def training_phase(data_loader, config, timestamp, optimize_hyperparams=False, save_model=True):

    logger.info("\n" + "=" * 70)
    logger.info("PHASE 2: CLASSIFIER TRAINING")
    logger.info("=" * 70)
    
    classifier = train_classifier(
        data_loader,
        config,
        timestamp,
        optimize_hyperparams=optimize_hyperparams
    )
    
    if not save_model:
        logger.info("Model was not saved (save_model=False)")
    
    return classifier


def testing_phase(classifier, data_loader, config, num_samples=5):

    logger.info("\n" + "=" * 70)
    logger.info("PHASE 3: TESTING ON EXAMPLE SAMPLES")
    logger.info("=" * 70)
    
    test_classifier_on_samples(classifier, data_loader, num_samples=num_samples)


def evaluation_phase(classifier, data_loader, config, logger=None):

    if logger is None:
        logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 4: COMPLETE EVALUATION WITH VISUALIZATIONS")
    logger.info("=" * 70)
    
    test_all_combinations = getattr(config, 'svm_test_all_combinations', False)
    
    results = None
    if test_all_combinations and hasattr(classifier, 'last_grid_search') and classifier.last_grid_search is not None:
        logger.info("\nTesting ALL parameter combinations from Grid Search...")
        evaluate_all_parameter_combinations(classifier, data_loader, config, logger=logger)
    else:
        logger.info("\nTesting the best model...")
        results = collect_predictions_and_generate_reports(classifier, data_loader, config, logger=logger)
    
    logger.info("\nEvaluation completed")
    
    return results


def evaluate_all_parameter_combinations(classifier, data_loader, config, logger=None):

    if logger is None:
        logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION OF ALL PARAMETER COMBINATIONS")
    logger.info("=" * 70)
    
    grid_search = classifier.last_grid_search
    cv_results = grid_search.cv_results_
    
    if not hasattr(classifier, 'X_train') or not hasattr(classifier, 'y_train'):
        logger.error("Missing training data in classifier. Cannot train models.")
        return
    
    X_train = classifier.X_train
    y_train = classifier.y_train
    
    num_combinations = len(cv_results['params'])
    logger.info(f"Found {num_combinations} parameter combinations")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"all_combinations_{timestamp}.txt"
    report_path = config.outputs_dir / "reports" / report_filename
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("SVM PARAMETER COMBINATIONS REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Combinations: {num_combinations}\n")
        f.write(f"Wavelets: {config.wavelets_dir}\n")
        f.write(f"Train CSV: {config.train_csv_path}\n")
        f.write(f"Test CSV: {config.test_csv_path}\n")
        f.write("=" * 80 + "\n\n")
        
        for i, params in enumerate(cv_results['params']):
            logger.info(f"\n{'='*60}")
            logger.info(f"COMBINATION {i+1}/{num_combinations}")
            logger.info(f"Parameters: {params}")
            logger.info(f"CV F1-Score: {cv_results['mean_test_score'][i]:.4f} (±{cv_results['std_test_score'][i]:.4f})")
            logger.info(f"{'='*60}")
            
            from sklearn.svm import SVC
            model = SVC(**params, random_state=config.random_state, probability=True)
            model.fit(X_train, y_train)
            
            logger.info("Collecting predictions per image and per patient...")
            
            y_true_images = []
            y_pred_images = []
            
            y_true_patient = []
            y_pred_patient = []
            true_thresholds = []
            pred_thresholds = []
            
            for sample_idx, sample in enumerate(data_loader.samples):
                valid_paths = {k: p for k, p in sample.image_paths.items() if p is not None}
                if not valid_paths:
                    continue
                
                detected_intensities = []
                
                for intensity_level, img_path in valid_paths.items():
                    try:
                        img = data_loader.load_image(img_path)
                        if img is None:
                            continue
                        
                        features = classifier.feature_extractor.extract_features(img)
                        features_scaled = classifier.scaler.transform(features.reshape(1, -1))
                        y_pred_img = model.predict(features_scaled)[0]
                        
                        has_wave_v_true = sample.has_wave_v.get(intensity_level, False)
                        
                        y_true_images.append(1 if has_wave_v_true else 0)
                        y_pred_images.append(y_pred_img)
                        
                        if y_pred_img == 1:
                            detected_intensities.append(intensity_level)
                    
                    except Exception as e:
                        logger.warning(f"Processing error for {img_path}: {e}")
                        continue
                
                true_wave_v_intensities = [
                    lvl for lvl in config.intensities 
                    if sample.has_wave_v.get(lvl, False)
                ]
                
                has_wave_v_true = len(true_wave_v_intensities) > 0
                true_threshold = min(true_wave_v_intensities) if true_wave_v_intensities else 100
                
                has_wave_v_pred = len(detected_intensities) > 0
                pred_threshold = min(detected_intensities) if detected_intensities else 100
                
                y_true_patient.append(1 if has_wave_v_true else 0)
                y_pred_patient.append(1 if has_wave_v_pred else 0)
                true_thresholds.append(true_threshold)
                pred_thresholds.append(pred_threshold)
            
            y_true_images = np.array(y_true_images)
            y_pred_images = np.array(y_pred_images)
            y_true_patient = np.array(y_true_patient)
            y_pred_patient = np.array(y_pred_patient)
            true_thresholds = np.array(true_thresholds)
            pred_thresholds = np.array(pred_thresholds)
            
            acc_images = accuracy_score(y_true_images, y_pred_images)
            f1_images = f1_score(y_true_images, y_pred_images, zero_division=0)
            precision_images = precision_score(y_true_images, y_pred_images, zero_division=0)
            recall_images = recall_score(y_true_images, y_pred_images, zero_division=0)
            cm_images = confusion_matrix(y_true_images, y_pred_images)
            
            acc_patient = accuracy_score(y_true_patient, y_pred_patient)
            f1_patient = f1_score(y_true_patient, y_pred_patient, zero_division=0)
            precision_patient = precision_score(y_true_patient, y_pred_patient, zero_division=0)
            recall_patient = recall_score(y_true_patient, y_pred_patient, zero_division=0)
            cm_patient = confusion_matrix(y_true_patient, y_pred_patient)
            
            logger.info(f"Results per image - Acc: {acc_images:.4f}, F1: {f1_images:.4f}")
            logger.info(f"Results per patient - Acc: {acc_patient:.4f}, F1: {f1_patient:.4f}")
            
            f.write(f"KOMBINACJA_{i+1}\n")
            
            param_str = " ".join([f"{k}={v}" for k, v in params.items()])
            f.write(f"PARAMS {param_str}\n")
            f.write(f"TRAIN cv_f1={cv_results['mean_test_score'][i]:.6f} cv_std={cv_results['std_test_score'][i]:.6f}\n")
            
            f.write(f"TEST_IMG n={len(y_true_images)} acc={acc_images:.6f} f1={f1_images:.6f} prec={precision_images:.6f} rec={recall_images:.6f}\n")
            f.write(f"CM_IMG TN={cm_images[0,0]} FP={cm_images[0,1]} FN={cm_images[1,0]} TP={cm_images[1,1]}\n")
            
            f.write(f"TEST_PAT n={len(y_true_patient)} acc={acc_patient:.6f} f1={f1_patient:.6f} prec={precision_patient:.6f} rec={recall_patient:.6f}\n")
            f.write(f"CM_PAT TN={cm_patient[0,0]} FP={cm_patient[0,1]} FN={cm_patient[1,0]} TP={cm_patient[1,1]}\n")
            
            f.write("THRESHOLD_MATRIX\n")
            threshold_matrix = {}
            for true_thr, pred_thr in zip(true_thresholds, pred_thresholds):
                key = (int(true_thr), int(pred_thr))
                threshold_matrix[key] = threshold_matrix.get(key, 0) + 1
            
            f.write("          |")
            for intensity in config.intensities:
                f.write(f"   {intensity:2d}")
            f.write("\n")
            
            for true_intensity in config.intensities:
                f.write(f"    {true_intensity:2d} dB  |")
                for pred_intensity in config.intensities:
                    count = threshold_matrix.get((true_intensity, pred_intensity), 0)
                    if count > 0:
                        f.write(f"    {count:1d}")
                    else:
                        f.write("     ")
                f.write("\n")
            
            errors = np.abs(true_thresholds - pred_thresholds)
            f.write(f"THRESHOLD_STATS exact={np.sum(errors == 0)} within10={np.sum(errors <= 10)} within20={np.sum(errors <= 20)}\n")
            f.write("\n")
        
        f.write("END\n")
    
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION OF ALL COMBINATIONS COMPLETED")
    logger.info(f"Tested {num_combinations} parameter combinations")
    logger.info(f"Combined report saved: {report_path}")
    logger.info("=" * 70)

def run_training_only(optimize_hyperparams=False):
    global config, logger, timestamp
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config = ProjectConfig.from_defaults()
    set_config(config)
    
    log_file = config.logs_dir / f"training_only_{timestamp}.log"
    logger = setup_logger('ABR_Training', log_file=log_file, level=10)
    
    logger.info("=" * 70)
    logger.info("MODE: TRAINING ONLY")
    logger.info("=" * 70)
    
    train_loader, _ = load_data_phase(config, split="train")
    if train_loader is None:
        return None, None
    
    classifier = training_phase(train_loader, config, timestamp, optimize_hyperparams=optimize_hyperparams)
    
    logger.info("\nTraining completed")
    return classifier, train_loader


def run_evaluation_only(model_path, use_csv=True):
    global config, logger, timestamp
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config = ProjectConfig.from_defaults()
    set_config(config)
    
    log_file = config.logs_dir / f"evaluation_only_{timestamp}.log"
    logger = setup_logger('ABR_Evaluation', log_file=log_file, level=10)
    
    logger.info("=" * 70)
    logger.info("MODE: EVALUATION ONLY")
    logger.info("=" * 70)
    logger.info(f"Model: {model_path}")
    
    classifier = SVMBinaryClassifier(config)
    classifier.load_model(Path(model_path))
    logger.info("Model loaded")
    
    test_loader, _ = load_data_phase(config, split="test", use_csv=use_csv)
    if test_loader is None:
        return None, None
    
    evaluation_phase(classifier, test_loader, config)
    
    logger.info("\nEvaluation completed")
    logger.info(f"Reports available at: {config.outputs_dir / 'reports'}")
    return classifier, test_loader


