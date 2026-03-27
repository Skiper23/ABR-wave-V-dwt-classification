import sys
from pathlib import Path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from src.batch_processor import discover_wavelet_folders
from src.config.config_manager import set_config, ProjectConfig
from src.optimized_pipeline import OptimizedPipeline
from src.pipeline_workflow import load_data_phase, prepare_dataset_for_training
from datetime import datetime
from src.utils.logging_utils import setup_logger, get_logger

FILTER_WAVELETS = None  # None = all_wavelets
CACHE_FOLDER  = 'future_cache' 
DATA_PARALLEL_FOLDER = "data_parallel"
WIDTH = 50
HEIGHT = 54
OFFSET1 = -25
OFFSET2 = -5
FILTER_SIZES = [f'{WIDTH}x{HEIGHT}']  # None for all
USE_ALL_INTENSITIES = True  # True = 0-100 by 10, False = [0, 50, 100]
INTENSITIES_TO_USE = [80]  # use only if use USE_ALL_INTENSITIES=False
GPU_BATCH_SIZE = 64  
USE_MEMORY_MAPPED = True  # Memory-mapped features
OPTIMIZE_HYPERPARAMS = False  # Grid search 

def load_and_prepare_shared_data():
    logger = get_logger(__name__)
    config = ProjectConfig.from_defaults()
    
    data_size_key = f"{WIDTH}_{HEIGHT}_{OFFSET1}_{OFFSET2}"
    config.apply_segmentation_paths(data_size_key)
    
    set_config(config)
    
    logger.info("Loading data...")
    train_loader, train_stats = load_data_phase(config, split="train", use_csv=True)
    
    if train_loader is None:
        logger.error("Failed to load training data.")
        return None
    
    test_loader, test_stats = load_data_phase(config, split="test", use_csv=True)
    
    if test_loader is None:
        logger.error("Failed to load test data.")
        return None
    
    logger.info(f"Train samples: {len(train_loader.samples)}")
    logger.info(f"Test samples: {len(test_loader.samples)}")
    
    X_train, y_train, train_metadata = prepare_dataset_for_training(
        train_loader,
        logger
    )
    
    X_test, y_test, test_metadata = prepare_dataset_for_training(
        test_loader,
        logger
    )
    
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "train_loader": train_loader,
        "test_loader": test_loader,
    }
    
def run_optimized_pipeline_for_variant(
    variant: dict,
    use_all_intensities: bool,
    project_root: Path,
    gpu_batch_size: int,
    optimize_hyperparams: bool,
    data_to_pipeline: dict
) -> dict:
    """
    Run optimized pipeline for a single wavelet variant.
    
    Returns:
        result: Dict with evaluation metrics.
    """
    folder_name = variant['folder_name']
    data_path = variant['path']
    
    logger = get_logger(__name__)
    logger.info(f"Processing: {folder_name}")
    
    config = ProjectConfig.from_defaults()
    config.wavelets_dir = data_path
    
    width = variant['width']
    height = variant['height']
    offset1 = variant['offset1']
    offset2 = variant['offset2']
    data_size_key = f"{width}_{height}_{offset1}_{offset2}"
    config.apply_segmentation_paths(data_size_key)
    
    if use_all_intensities:
        config.intensities = list(range(0, 101, 10))
    else:
        config.intensities = INTENSITIES_TO_USE
    
    set_config(config)
    
    folder_name = variant['folder_name']
    X_train = data_to_pipeline['X_train']
    y_train = data_to_pipeline['y_train']
    X_test = data_to_pipeline['X_test']
    y_test = data_to_pipeline['y_test']
    test_loader = data_to_pipeline['test_loader']

    logger.info(f"Training set: {len(X_train)} images")
    logger.info(f"Test set: {len(X_test)} images")
    cache_dir = project_root / CACHE_FOLDER / folder_name
    
    pipeline = OptimizedPipeline(
        config=config,
        gpu_batch_size=gpu_batch_size,
        use_mmap=USE_MEMORY_MAPPED,
        cache_dir=cache_dir
    )
    
    logger.info("Training pipeline...")
    pipeline.train(
        images=X_train,
        labels=y_train,
        optimize_hyperparams=optimize_hyperparams
    )
    
    logger.info("Evaluating pipeline...")
    results = pipeline.evaluate(
        images=X_test,
        labels=y_test,
        test_loader=test_loader
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = pipeline.generate_report(
        evaluation_results=results,
        timestamp=timestamp
    )
    
    logger.info(f"Report saved: {report_path}")
    
    return {
        'folder_name': folder_name,
        'accuracy': results['accuracy'],
        'precision': results['precision'],
        'recall': results['recall'],
        'f1': results['f1'],
        'report_path': str(report_path),
        'extraction_time': results['extraction_time'],
        'prediction_time': results['prediction_time']
    }


def main():
    setup_logger(__name__)
    logger = get_logger(__name__)
    
    project_root = Path(__file__).parent
    all_folders = discover_wavelet_folders(project_root, DATA_PARALLEL_FOLDER)
    
    unique_folders = {}
    for folder_dict in all_folders:
        key = folder_dict['folder_name']
        if key in unique_folders:
            if folder_dict.get('is_parallel_structure', False):
                unique_folders[key] = folder_dict
        else:
            unique_folders[key] = folder_dict
    
    all_folders = list(unique_folders.values())
    
    if FILTER_WAVELETS or FILTER_SIZES:
        filtered = []
        for folder_dict in all_folders:
            if FILTER_WAVELETS and folder_dict['wavelet'] not in FILTER_WAVELETS:
                continue
            if FILTER_SIZES:
                size_str = f"{folder_dict['width']}x{folder_dict['height']}"
                if size_str not in FILTER_SIZES:
                    continue
            filtered.append(folder_dict)
        all_folders = filtered
    
    all_folders.sort(key=lambda x: (x['size_key'], x['wavelet']))
    
    print("=" * 80)
    print("OPTIMIZED PIPELINE - BATCH PROCESSING")
    print("=" * 80)
    print(f"Variants found: {len(all_folders)}")
    print(f"GPU batch size: {GPU_BATCH_SIZE}")
    print(f"Memory-mapped: {USE_MEMORY_MAPPED}")
    print(f"Intensities: {'0-100 (step 10)' if USE_ALL_INTENSITIES else '[0, 50, 100]'}")
    print("=" * 80)
    
    if not all_folders:
        print("[ERROR] No variants found!")
        return
    
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_summary_path = project_root / f"optimized_batch_summary_{batch_timestamp}.txt"
    
    with open(batch_summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("OPTIMIZED PIPELINE - BATCH SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Variants: {len(all_folders)}\n")
        f.write(f"GPU batch size: {GPU_BATCH_SIZE}\n")
        f.write(f"Memory-mapped: {USE_MEMORY_MAPPED}\n")
        f.write("=" * 80 + "\n\n")
    
    results = []
    data_to_pipeline = load_and_prepare_shared_data()

    for i, variant in enumerate(all_folders, 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{len(all_folders)}] Processing: {variant['folder_name']}")
        print(f"{'='*80}")
        
        try:
            result = run_optimized_pipeline_for_variant(
                variant=variant,
                use_all_intensities=USE_ALL_INTENSITIES,
                project_root=project_root,
                gpu_batch_size=GPU_BATCH_SIZE,
                optimize_hyperparams=OPTIMIZE_HYPERPARAMS,
                data_to_pipeline=data_to_pipeline
            )
            
            if result is None:
                logger.warning(f"Skipped (no data): {variant['folder_name']}")
                with open(batch_summary_path, 'a', encoding='utf-8') as f:
                    f.write(f"[{i}/{len(all_folders)}] {variant['folder_name']}\n")
                    f.write(f"  SKIPPED: No data loaded\n\n")
                continue
            
            results.append(result)
            
            with open(batch_summary_path, 'a', encoding='utf-8') as f:
                f.write(f"[{i}/{len(all_folders)}] {result['folder_name']}\n")
                f.write(f"  Accuracy:  {result['accuracy']:.4f}\n")
                f.write(f"  Precision: {result['precision']:.4f}\n")
                f.write(f"  Recall:    {result['recall']:.4f}\n")
                f.write(f"  F1-Score:  {result['f1']:.4f}\n")
                f.write(f"  Extract time: {result['extraction_time']:.2f}s\n")
                f.write(f"  Predict time: {result['prediction_time']:.2f}s\n")
                f.write(f"  Report: {result['report_path']}\n")
                f.write("\n")
            
            print(f"Success: Accuracy={result['accuracy']:.4f}")
            
        except Exception as e:
            logger.error(f"Failed: {e}", exc_info=True)
            
            with open(batch_summary_path, 'a', encoding='utf-8') as f:
                f.write(f"[{i}/{len(all_folders)}] {variant['folder_name']}\n")
                f.write(f"  ERROR: {str(e)}\n\n")
    
    print("\n" + "=" * 80)
    print("BATCH PROCESSING COMPLETED")
    print("=" * 80)
    print(f"Total variants: {len(all_folders)}")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(all_folders) - len(results)}")
    print(f"Summary saved: {batch_summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
