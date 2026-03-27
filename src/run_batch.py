"""
Script to run batch processing for all wavelet variants.

Usage examples:

1. Process ALL variants (all dwt_* folders):
   python run_batch.py

2. Process only one specific folder:
   python run_batch.py --mode single --folder dwt_db4_64x64_-10_-10

3. Process all variants without hyperparameter optimization (faster):
   python run_batch.py --optimize False

4. Process all variants with phase-3 testing (5 samples):
   python run_batch.py --test-samples 5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from batch_processor import run_batch_processing
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Batch processing for all wavelet variants',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--mode', 
        type=str, 
        default='all', 
        choices=['all', 'single'],
        help='Mode: "all" = all variants, "single" = one specific folder'
    )
    
    parser.add_argument(
        '--folder', 
        type=str, 
        default=None,
        help='Folder name for mode=single, for example dwt_db4_50x54_-5_-25'
    )
    
    parser.add_argument(
        '--optimize', 
        type=lambda x: x.lower() == 'true', 
        default=True,
        help='Enable SVM hyperparameter optimization: True/False (default: True)'
    )
    
    parser.add_argument(
        '--test-samples', 
        type=int, 
        default=0,
        help='Number of samples for phase-3 testing (0 = skip phase 3)'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'single' and not args.folder:
        print("Error: 'single' mode requires --folder")
        parser.print_help()
        sys.exit(1)
    
    print("=" * 80)
    print("BATCH PROCESSING - CONFIGURATION")
    print("=" * 80)
    print(f"Mode: {args.mode}")
    if args.mode == 'single':
        print(f"Folder: {args.folder}")
    print(f"Hyperparameter optimization: {args.optimize}")
    print(f"Test samples (phase 3): {args.test_samples}")
    print("=" * 80)
    print()
    
    run_batch_processing(
        mode=args.mode,
        optimize_hyperparams=args.optimize,
        test_samples=args.test_samples,
        specific_folder=args.folder
    )
