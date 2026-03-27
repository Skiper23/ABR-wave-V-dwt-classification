"""
Module for batch processing all data variants (wavelets, sizes).
Automatically discovers all dwt_* folders and processes them in an optimized order.
"""
import re
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

from config.config_manager import set_config, ProjectConfig
from utils.logging_utils import setup_logger
from datetime import datetime
import numpy as np
from sklearn.metrics import confusion_matrix


def parse_wavelet_folder_name(folder_name: str) -> Dict[str, str]:
    """
    Parses a wavelet folder name and returns its components.
    
    Format: dwt_<wavelet>_<width>x<height>_<offset1>_<offset2>
    Example: dwt_db4_115x54_-40_-5
    
    Returns:
        Dict with keys: wavelet, width, height, offset1, offset2, size_key
    """
    pattern = r'dwt_([^_]+)_(\d+)x(\d+)_(-?\d+)_(-?\d+)'
    match = re.match(pattern, folder_name)
    
    if not match:
        return None
    
    wavelet, width, height, offset1, offset2 = match.groups()
    
    return {
        'wavelet': wavelet,
        'width': int(width),
        'height': int(height),
        'offset1': int(offset1),
        'offset2': int(offset2),
        'size_key': f"{width}x{height}_{offset1}_{offset2}",  # For grouping
        'folder_name': folder_name
    }


def discover_wavelet_folders(project_root: Path, data_parallel_folder_name: str = "data_parallel") -> List[Dict]:
    """
    Scans the data_parallel/ folder for all dwt_* folders.
    
    ONLY data_parallel/ is scanned - all wavelets are expected there.
    Structure: data_parallel/{size}/dwt_wavelet_size/
    
    Args:
        project_root: Path to the project root directory
    
    Returns:
        List of dictionaries with information about each variant
    """
    wavelet_folders = []
    
    data_parallel = project_root / data_parallel_folder_name
    if not data_parallel.exists():
        return wavelet_folders
    
    for size_folder in data_parallel.iterdir():
        if size_folder.is_dir():
            for folder in size_folder.iterdir():
                if folder.is_dir() and folder.name.startswith('dwt_'):
                    parsed = parse_wavelet_folder_name(folder.name)
                    if parsed:
                        parsed['path'] = folder
                        parsed['is_parallel_structure'] = True
                        wavelet_folders.append(parsed)
    
    return wavelet_folders


def group_and_sort_folders(folders: List[Dict]) -> List[List[Dict]]:
    """
    Groups folders by size (size_key) and sorts the groups.
    
    Optimization: all wavelets with the same size are processed together
    to avoid reloading the same input data multiple times.
    
    Returns:
        List of groups, where each group contains variants of the same size
    """
    groups = defaultdict(list)
    for folder in folders:
        groups[folder['size_key']].append(folder)
    
    for size_key in groups:
        groups[size_key].sort(key=lambda x: x['wavelet'])
    
    sorted_groups = []
    for size_key in sorted(groups.keys()):
        sorted_groups.append(groups[size_key])
    
    return sorted_groups


def compute_intensity_confusion_matrix(
    true_thresholds: np.ndarray,
    pred_thresholds: np.ndarray,
    intensities: List[int]
) -> np.ndarray:
    """
    Computes a 10x10 confusion matrix for intensity thresholds.
    
    Args:
        true_thresholds: Ground-truth intensity thresholds (n_patients,)
        pred_thresholds: Predicted intensity thresholds (n_patients,)
        intensities: List of intensities (np. [0, 10, 20, ..., 100])
    
    Returns:
        Confusion matrix (len(intensities), len(intensities))
    """
    n_intensities = len(intensities)
    cm = np.zeros((n_intensities, n_intensities), dtype=int)
    
    intensity_to_idx = {intensity: idx for idx, intensity in enumerate(intensities)}
    
    for true_val, pred_val in zip(true_thresholds, pred_thresholds):
        true_val = int(true_val)
        pred_val = int(pred_val)
        
        if true_val in intensity_to_idx and pred_val in intensity_to_idx:
            true_idx = intensity_to_idx[true_val]
            pred_idx = intensity_to_idx[pred_val]
            cm[true_idx, pred_idx] += 1
    
    return cm


def append_result_to_batch_summary(
    summary_path: Path,
    result: Dict,
    progress: str
):
    """
    Appends a single variant result to the cumulative batch report.
    
    Args:
        summary_path: Path to the batch_summary file
        result: Dictionary with variant results
        progress: Progress string (e.g. "15/100")
    """
    with open(summary_path, 'a', encoding='utf-8') as f:
        f.write(f"[{progress}] {result['folder']}\n")
        f.write(f"  Wavelet: {result['wavelet']}\n")
        f.write(f"  Size: {result['size']}\n")
        f.write(f"  Status: {result['status']}\n")
        
        if result['status'] == 'SUCCESS':
            acc = result.get('accuracy', 0)
            exact = result.get('threshold_exact', 0)
            within_10 = result.get('threshold_within_10', 0)
            within_20 = result.get('threshold_within_20', 0)
            
            f.write("  SUCCESS\n")
            f.write(f"    • Accuracy (Binary): {acc:.4f} ({acc:.2%})\n")
            f.write(f"    • Exact threshold (±0 dB): {exact:.4f} ({exact:.2%})\n")
            f.write(f"    • Threshold ±10 dB: {within_10:.4f} ({within_10:.2%})\n")
            f.write(f"    • Threshold ±20 dB: {within_20:.4f} ({within_20:.2%})\n")
        elif 'SKIPPED' in result['status']:
            f.write("  SKIPPED\n")
        else:
            f.write("  ERROR\n")
        
        f.write("\n")

def save_variant_summary(
    output_dir: Path,
    variant_name: str,
    wavelet: str,
    size_key: str,
    config_info: Dict,
    metrics: Dict,
    confusion_mat: np.ndarray,
    intensity_confusion_mat: np.ndarray,
    intensities: List[int],
    timestamp: str
):
    """
    Saves a minimal report for a single batch variant.
    
    Format:
    - Header with configuration
    - Metrics (accuracy, precision, recall, F1)
    - Confusion matrix 2x2 (binary: V/No V)
    - Confusion matrix 10x10 (intensity thresholds per patient)
    """
    report_dir = output_dir / "batch_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = report_dir / f"{variant_name}_{timestamp}.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"BATCH PROCESSING - VARIANT REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("CONFIGURATION:\n")
        f.write(f"  Wavelet: {wavelet}\n")
        f.write(f"  Size: {size_key}\n")
        f.write(f"  Folder: {variant_name}\n")
        f.write(f"  Timestamp: {timestamp}\n\n")
        
        if config_info:
            f.write("SVM PARAMETERS:\n")
            for key, val in config_info.items():
                f.write(f"  {key}: {val}\n")
            f.write("\n")
        
        f.write("METRICS (PER IMAGE - BINARY CLASSIFICATION):\n")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                f.write(f"  {metric_name}: {value:.4f}\n")
            else:
                f.write(f"  {metric_name}: {value}\n")
        f.write("\n")
        
        f.write("2x2 CONFUSION MATRIX (BINARY CLASSIFICATION: V/NO V):\n")
        f.write(f"                Predicted\n")
        f.write(f"              0 (No V)  1 (V)\n")
        f.write(f"Actual 0    [{confusion_mat[0,0]:6d}  {confusion_mat[0,1]:6d}]\n")
        f.write(f"       1    [{confusion_mat[1,0]:6d}  {confusion_mat[1,1]:6d}]\n")
        f.write("\n")
        
        f.write("10x10 CONFUSION MATRIX (INTENSITY THRESHOLDS PER PATIENT):\n")
        f.write("Rows: True threshold | Columns: Predicted threshold\n")
        f.write("Intensities: " + ", ".join(str(i) for i in intensities) + "\n\n")
        
        f.write("     |")
        for intensity in intensities:
            f.write(f" {intensity:>4}")
        f.write("\n")
        f.write("-----+" + "-----" * len(intensities) + "\n")
        
        for i, true_intensity in enumerate(intensities):
            f.write(f" {true_intensity:>3} |")
            for j, pred_intensity in enumerate(intensities):
                count = intensity_confusion_mat[i, j]
                f.write(f" {count:>4}")
            f.write("\n")
        
        f.write("\n")
        
        f.write("INTENSITY THRESHOLD STATISTICS:\n")
        
        exact_match = np.trace(intensity_confusion_mat)
        total_patients = np.sum(intensity_confusion_mat)
        exact_pct = (exact_match / total_patients * 100) if total_patients > 0 else 0
        
        f.write(f"  Exact match: {exact_match}/{total_patients} ({exact_pct:.1f}%)\n")
        
        within_10 = 0
        for i in range(len(intensities)):
            for j in range(max(0, i-1), min(len(intensities), i+2)):
                within_10 += intensity_confusion_mat[i, j]
        within_10_pct = (within_10 / total_patients * 100) if total_patients > 0 else 0
        f.write(f"  Within ±10 dB: {within_10}/{total_patients} ({within_10_pct:.1f}%)\n")
        
        within_20 = 0
        for i in range(len(intensities)):
            for j in range(max(0, i-2), min(len(intensities), i+3)):
                within_20 += intensity_confusion_mat[i, j]
        within_20_pct = (within_20 / total_patients * 100) if total_patients > 0 else 0
        f.write(f"  Within ±20 dB: {within_20}/{total_patients} ({within_20_pct:.1f}%)\n")
        
        f.write("\n")
        f.write("=" * 80 + "\n")
    
    return report_path


def get_paths_for_size(size_key: str, base_config: ProjectConfig = None) -> Dict[str, Path]:
    """Return train/test CSV, image and label paths for a given size key."""
    config = base_config or ProjectConfig.from_defaults()

    parts = size_key.replace('x', '_').split('_')
    if len(parts) == 4:
        width, height, offset1, offset2 = parts
    else:
        width, height, offset1, offset2 = "50", "54", "-25", "-5"

    normalized_size = f"{width}_{height}_{offset1}_{offset2}"
    config.apply_segmentation_paths(normalized_size)

    return {
        'train_csv': config.csv_file_train,
        'test_csv': config.csv_file_test,
        'train_images': config.images_base_dir_train,
        'train_labels': config.labels_base_dir_train,
        'test_images': config.images_base_dir_test,
        'test_labels': config.labels_base_dir_test,
    }


def run_batch_processing(
    mode: str = "all",
    optimize_hyperparams: bool = True,
    test_samples: int = 0,
    specific_folder: str = None
):
    """
    Runs batch processing for all variants.
    
    Args:
        mode: "all" processes all variants, "single" processes only specific_folder
        optimize_hyperparams: whether to optimize SVM hyperparameters
        test_samples: number of samples for phase 3 (0 = skip)
        specific_folder: specific folder name (for mode="single")
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("data/outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"batch_processing_{timestamp}.log"
    logger = setup_logger('BatchProcessor', log_file=log_file, level=10)
    
    logger.info("=" * 80)
    logger.info("BATCH PROCESSING - MASS VARIANT PROCESSING")
    logger.info("=" * 80)
    logger.info(f"Mode: {mode}")
    logger.info(f"Optimize hyperparams: {optimize_hyperparams}")
    logger.info(f"Test samples: {test_samples}")
    
    project_root = Path(__file__).parent.parent
    data_parallel = project_root / "data_parallel"
    
    if not data_parallel.exists():
        logger.error(f"data_parallel folder does not exist: {data_parallel}")
        return
    
    logger.info(f"\nScanning folder: {data_parallel}")
    all_folders = discover_wavelet_folders(project_root)
    logger.info(f"Found {len(all_folders)} wavelet folders")
    
    if len(all_folders) == 0:
        logger.warning("No folders to process!")
        return
    
    if mode == "single":
        if not specific_folder:
            logger.error("Mode='single' requires the specific_folder parameter")
            return
        
        all_folders = [f for f in all_folders if f['folder_name'] == specific_folder]
        if len(all_folders) == 0:
            logger.error(f"Folder not found: {specific_folder}")
            return
        logger.info(f"Single mode - processing: {specific_folder}")
    
    grouped_folders = group_and_sort_folders(all_folders)
    logger.info(f"\nGrouped into {len(grouped_folders)} group(s) by size")
    
    logger.info("\nProcessing plan:")
    for i, group in enumerate(grouped_folders, 1):
        size_key = group[0]['size_key']
        wavelets = [f['wavelet'] for f in group]
        logger.info(f"  Group {i} - Size {size_key}:")
        logger.info(f"    Wavelets: {', '.join(wavelets)}")
    
    total_variants = sum(len(group) for group in grouped_folders)
    current_variant = 0
    
    results_summary = []

    base_config = ProjectConfig.from_defaults()
    
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_report_path = base_config.outputs_dir / "batch_reports" / f"batch_summary_{batch_timestamp}.txt"
    summary_report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("BATCH PROCESSING - INCREMENTAL REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Timestamp: {batch_timestamp}\n")
        f.write(f"Total number of variants to process: {total_variants}\n\n")
        f.write("=" * 80 + "\n")
        f.write("PROCESSING PROGRESS\n")
        f.write("=" * 80 + "\n\n")
    
    logger.info(f"Incremental report: {summary_report_path}")
    
    for group_idx, group in enumerate(grouped_folders, 1):
        size_key = group[0]['size_key']
        logger.info("\n" + "=" * 80)
        logger.info(f"GROUP {group_idx}/{len(grouped_folders)} - SIZE: {size_key}")
        logger.info("=" * 80)
        
        paths = get_paths_for_size(size_key, base_config)
        
        logger.info(f"\nPaths for size {size_key}:")
        logger.info(f"  Train CSV: {paths['train_csv']}")
        logger.info(f"  Test CSV: {paths['test_csv']}")
        logger.info(f"  Train images: {paths['train_images']}")
        logger.info(f"  Test images: {paths['test_images']}")
        
        logger.info("\n" + "-" * 80)
        logger.info("LOADING DATA (once per whole group)")
        logger.info("-" * 80)
        
        train_images_cache = None
        train_labels_cache = None
        
        try:
            import sys
            src_path = str(project_root)
            if src_path not in sys.path:
                sys.path.insert(0, src_path)
            
            from config.config_manager import ProjectConfig
            from data.data_loader import DataLoader
            
            temp_config = ProjectConfig.from_defaults()
            temp_config.csv_file_train = Path(paths['train_csv'])
            temp_config.csv_file_test = Path(paths['test_csv'])
            temp_config.images_base_dir_train = Path(paths['train_images'])
            temp_config.labels_base_dir_train = Path(paths['train_labels'])
            temp_config.images_base_dir_test = Path(paths['test_images'])
            temp_config.labels_base_dir_test = Path(paths['test_labels'])
            
            train_loader = DataLoader(temp_config, split="train")
            train_loader.load_data_from_csv()
            logger.info(f"Loaded {len(train_loader.samples)} training samples")
            
            test_loader = DataLoader(temp_config, split="test")
            test_loader.load_data_from_csv()
            logger.info(f"Loaded {len(test_loader.samples)} test samples")
            
            logger.info("\nLoading images (cache for entire group)...")
            
            from pipeline_workflow import prepare_dataset_for_training
            
            train_images_cache, train_labels_cache, _ = prepare_dataset_for_training(
                train_loader, logger=logger
            )
            logger.info(f"Training cache: {len(train_images_cache)} images")
            
            
        except Exception as e:
            logger.error(f"Data loading error for size {size_key}: {e}")
            logger.exception("Details:")
            for folder_info in group:
                results_summary.append({
                    'folder': folder_info['folder_name'],
                    'wavelet': folder_info['wavelet'],
                    'size': size_key,
                    'status': f'FAILED: Data loading error - {str(e)}'
                })
            continue
        
        for folder_info in group:
            current_variant += 1
            
            logger.info("\n" + "-" * 80)
            logger.info(f"VARIANT {current_variant}/{total_variants}")
            logger.info(f"Wavelet: {folder_info['wavelet']}")
            logger.info(f"Folder: {folder_info['folder_name']}")
            logger.info("-" * 80)
            
            try:
                config = ProjectConfig.from_defaults()
                
                config.wavelets_dir = Path("../data") / folder_info['folder_name']
                
                config.svm_C = 10.0
                config.svm_kernel = 'rbf'
                config.svm_gamma = 'scale'
                config.svm_class_weight = 'balanced'
                logger.info(f"\nBATCH MODE: Using fixed SVM parameters (C={config.svm_C}, kernel={config.svm_kernel}, gamma={config.svm_gamma}, class_weight={config.svm_class_weight})")

                set_config(config)
                
                logger.info(f"Wavelets dir: {config.wavelets_dir}")
                logger.info(f"Cache status: Training images = {'ACTIVE' if train_images_cache is not None else 'NONE'}")
                
                from pipeline_workflow import train_classifier, evaluation_phase
                from datetime import datetime as dt
                
                variant_timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
                
                logger.info("\nTRAINING PHASE")
                classifier = train_classifier(
                    train_loader,
                    config,
                    variant_timestamp,
                    optimize_hyperparams=False,  # Grid Search disabled
                    logger=logger,
                    preloaded_images=train_images_cache,  # ← CACHE
                    preloaded_labels=train_labels_cache   # ← CACHE
                )
                
                logger.info("\nEVALUATION PHASE")
                eval_results = evaluation_phase(classifier, test_loader, config, logger=logger)
                
                if eval_results:
                    y_true = eval_results['y_true_images']
                    y_pred = eval_results['y_pred_images']
                    
                    true_thresholds = eval_results['true_thresholds']
                    pred_thresholds = eval_results['pred_thresholds']
                    
                    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                    
                    metrics = {
                        'Accuracy': accuracy_score(y_true, y_pred),
                        'Precision': precision_score(y_true, y_pred, zero_division=0),
                        'Recall': recall_score(y_true, y_pred, zero_division=0),
                        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
                        'Total Images': len(y_true),
                        'True Positives': int(np.sum((y_true == 1) & (y_pred == 1))),
                        'True Negatives': int(np.sum((y_true == 0) & (y_pred == 0))),
                        'False Positives': int(np.sum((y_true == 0) & (y_pred == 1))),
                        'False Negatives': int(np.sum((y_true == 1) & (y_pred == 0)))
                    }
                    
                    cm = confusion_matrix(y_true, y_pred)
                    
                    intensities = temp_config.intensities  # [0, 10, 20, ..., 100]
                    intensity_cm = compute_intensity_confusion_matrix(
                        true_thresholds,
                        pred_thresholds,
                        intensities
                    )
                    
                    total_patients = np.sum(intensity_cm)
                    
                    exact_match = np.trace(intensity_cm)
                    exact_acc = (exact_match / total_patients) if total_patients > 0 else 0
                    
                    within_10 = 0
                    for i in range(len(intensities)):
                        for j in range(max(0, i-1), min(len(intensities), i+2)):
                            within_10 += intensity_cm[i, j]
                    within_10_acc = (within_10 / total_patients) if total_patients > 0 else 0
                    
                    within_20 = 0
                    for i in range(len(intensities)):
                        for j in range(max(0, i-2), min(len(intensities), i+3)):
                            within_20 += intensity_cm[i, j]
                    within_20_acc = (within_20 / total_patients) if total_patients > 0 else 0
                    
                    report_path = save_variant_summary(
                        output_dir=config.outputs_dir,
                        variant_name=folder_info['folder_name'],
                        wavelet=folder_info['wavelet'],
                        size_key=size_key,
                        config_info=eval_results.get('svm_params', {}),
                        metrics=metrics,
                        confusion_mat=cm,
                        intensity_confusion_mat=intensity_cm,
                        intensities=intensities,
                        timestamp=variant_timestamp
                    )
                    logger.info(f"Variant report saved: {report_path}")
                
                result_entry = {
                    'folder': folder_info['folder_name'],
                    'wavelet': folder_info['wavelet'],
                    'size': size_key,
                    'status': 'SUCCESS',
                    'accuracy': metrics.get('Accuracy', 0) if eval_results else 0,
                    'threshold_exact': exact_acc if eval_results else 0,
                    'threshold_within_10': within_10_acc if eval_results else 0,
                    'threshold_within_20': within_20_acc if eval_results else 0,
                    'svm_params': eval_results.get('svm_params', {}) if eval_results else {}
                }
                results_summary.append(result_entry)
                
                progress = f"{len(results_summary)}/{total_variants}"
                append_result_to_batch_summary(summary_report_path, result_entry, progress)
                
                logger.info(f"Variant {folder_info['folder_name']} - SUCCESS")
                
            except ValueError as ve:
                if "Insufficient number of classes" in str(ve):
                    logger.warning(f"Variant {folder_info['folder_name']} - SKIPPED (only one class in data)")
                    result_entry = {
                        'folder': folder_info['folder_name'],
                        'wavelet': folder_info['wavelet'],
                        'size': size_key,
                        'status': 'SKIPPED: Only one class in data'
                    }
                    results_summary.append(result_entry)
                    
                    progress = f"{len(results_summary)}/{total_variants}"
                    append_result_to_batch_summary(summary_report_path, result_entry, progress)
                else:
                    logger.error(f"Processing error {folder_info['folder_name']}: {ve}")
                    logger.exception("Error details:")
                    result_entry = {
                        'folder': folder_info['folder_name'],
                        'wavelet': folder_info['wavelet'],
                        'size': size_key,
                        'status': f'FAILED: {str(ve)}'
                    }
                    results_summary.append(result_entry)
                    
                    progress = f"{len(results_summary)}/{total_variants}"
                    append_result_to_batch_summary(summary_report_path, result_entry, progress)
                    
            except Exception as e:
                logger.error(f"Processing error {folder_info['folder_name']}: {e}")
                logger.exception("Error details:")
                
                result_entry = {
                    'folder': folder_info['folder_name'],
                    'wavelet': folder_info['wavelet'],
                    'size': size_key,
                    'status': f'FAILED: {str(e)}'
                }
                results_summary.append(result_entry)
                
                progress = f"{len(results_summary)}/{total_variants}"
                append_result_to_batch_summary(summary_report_path, result_entry, progress)
    
    logger.info("\n" + "=" * 80)
    logger.info("BATCH PROCESSING SUMMARY")
    logger.info("=" * 80)
    
    success_count = sum(1 for r in results_summary if r['status'] == 'SUCCESS')
    skipped_count = sum(1 for r in results_summary if 'SKIPPED' in r['status'])
    failed_count = len(results_summary) - success_count - skipped_count
    
    logger.info(f"Total variants: {len(results_summary)}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Skipped: {skipped_count}")
    logger.info(f"Errors: {failed_count}")
    
    logger.info("\nDetails:")
    for result in results_summary:
        if result['status'] == 'SUCCESS':
            acc = result.get('accuracy', 0)
            status_text = f"{result['status']} (Acc: {acc:.2%})"
        elif 'SKIPPED' in result['status']:
            status_text = result['status']
        else:
            status_text = result['status']
        logger.info(f"  {result['folder']} - {status_text}")
    
    logger.info("\n" + "=" * 80)
    logger.info("BATCH PROCESSING COMPLETED")
    logger.info("=" * 80)
    
    with open(summary_report_path, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("FINAL SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Completion timestamp: {datetime.now().strftime('%Y%m%d_%H%M%S')}\n")
        f.write(f"Total variants: {len(results_summary)}\n")
        f.write(f"Success: {success_count}\n")
        f.write(f"Skipped: {skipped_count}\n")
        f.write(f"Errors: {failed_count}\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("SVM CONFIGURATION (SHARED ACROSS ALL VARIANTS)\n")
        f.write("=" * 80 + "\n")
        
        svm_params = None
        for result in results_summary:
            if result['status'] == 'SUCCESS' and result.get('svm_params'):
                svm_params = result['svm_params']
                break
        
        if svm_params:
            f.write(f"  C: {svm_params.get('C', 'N/A')}\n")
            f.write(f"  gamma: {svm_params.get('gamma', 'N/A')}\n")
            f.write(f"  kernel: {svm_params.get('kernel', 'N/A')}\n")
            f.write(f"  class_weight: {svm_params.get('class_weight', 'N/A')}\n")
        else:
            f.write("  No SVM parameters available\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("AGGREGATE STATISTICS (SUCCESSFUL RUNS ONLY)\n")
        f.write("=" * 80 + "\n\n")
        
        successful_results = [r for r in results_summary if r['status'] == 'SUCCESS']
        
        if successful_results:
            best_acc = max(successful_results, key=lambda x: x.get('accuracy', 0))
            f.write(f"BEST ACCURACY (Binary):\n")
            f.write(f"  Folder: {best_acc['folder']}\n")
            f.write(f"  Wavelet: {best_acc['wavelet']}\n")
            f.write(f"  Size: {best_acc['size']}\n")
            f.write(f"  Accuracy: {best_acc['accuracy']:.4f} ({best_acc['accuracy']:.2%})\n\n")
            
            best_threshold = max(successful_results, key=lambda x: x.get('threshold_within_10', 0))
            f.write(f"BEST THRESHOLD ±10 dB:\n")
            f.write(f"  Folder: {best_threshold['folder']}\n")
            f.write(f"  Wavelet: {best_threshold['wavelet']}\n")
            f.write(f"  Size: {best_threshold['size']}\n")
            f.write(f"  Accuracy ±10 dB: {best_threshold['threshold_within_10']:.4f} ({best_threshold['threshold_within_10']:.2%})\n\n")
            
            avg_acc = np.mean([r['accuracy'] for r in successful_results])
            avg_exact = np.mean([r.get('threshold_exact', 0) for r in successful_results])
            avg_10 = np.mean([r.get('threshold_within_10', 0) for r in successful_results])
            avg_20 = np.mean([r.get('threshold_within_20', 0) for r in successful_results])
            
            f.write(f"AVERAGE RESULTS:\n")
            f.write(f"  Accuracy (Binary): {avg_acc:.4f} ({avg_acc:.2%})\n")
            f.write(f"  Exact threshold (±0 dB): {avg_exact:.4f} ({avg_exact:.2%})\n")
            f.write(f"  Threshold ±10 dB: {avg_10:.4f} ({avg_10:.2%})\n")
            f.write(f"  Threshold ±20 dB: {avg_20:.4f} ({avg_20:.2%})\n")
        else:
            f.write("  No successful results available for analysis\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    logger.info(f"\nAggregate report saved: {summary_report_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch processing for all wavelet variants')
    parser.add_argument('--mode', type=str, default='all', choices=['all', 'single'],
                       help='all = all variants, single = one specific folder')
    parser.add_argument('--folder', type=str, default=None,
                       help='Folder name for mode=single, e.g. dwt_db4_64x64_-10_-10')
    parser.add_argument('--optimize', type=bool, default=True,
                       help='Whether to optimize SVM hyperparameters (default: True)')
    parser.add_argument('--test-samples', type=int, default=0,
                       help='Number of samples for phase 3 (default: 0 = skip)')
    
    args = parser.parse_args()
    
    run_batch_processing(
        mode=args.mode,
        optimize_hyperparams=args.optimize,
        test_samples=args.test_samples,
        specific_folder=args.folder
    )

