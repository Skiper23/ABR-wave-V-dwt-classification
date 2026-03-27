"""
Generate 2D wavelet templates from ABR images using DWT + PCA.
"""

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pywt
from sklearn.decomposition import PCA
import cv2
from scipy.ndimage import zoom
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor
import time
import argparse


def load_and_preprocess_images(folder_path):
    images = []
    masks = []
    filenames = []
    original_images = []
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            img_path = os.path.join(folder_path, filename)
            img = Image.open(img_path).convert('L')
            img_array = np.array(img)
            
            original_images.append(img_array.copy())
            
            processed_img = img_array.copy()
            processed_img[processed_img < 255] = 0
            mask = (processed_img == 0)
            
            images.append(processed_img)
            masks.append(mask)
            filenames.append(filename)
    
    return images, masks, filenames, original_images


def apply_2d_dwt_with_masking(images, masks, wavelet='db4'):
    dwt_results = []
    for img, mask in zip(images, masks):
        coeffs = pywt.dwt2(img.astype(float), wavelet)
        cA, (cH, cV, cD) = coeffs
        
        mask_resized = cv2.resize(mask.astype(np.uint8), (cA.shape[1], cA.shape[0])) > 0
        cH_masked = cH * mask_resized
        cV_masked = cV * mask_resized
        cD_masked = cD * mask_resized
        
        masked_coeffs = (cA, (cH_masked, cV_masked, cD_masked))
        dwt_results.append(masked_coeffs)
    
    return dwt_results


def extract_2d_patterns_from_dwt(dwt_results, target_size):
    patterns_2d = []
    
    for coeffs in dwt_results:
        cA, (cH, cV, cD) = coeffs
        
        components = {'cA': cA, 'cH': cH, 'cV': cV, 'cD': cD}
        variances = {name: np.var(comp) for name, comp in components.items()}
        best_component = components[max(variances, key=variances.get)]
        
        if best_component.shape != target_size:
            scale_factors = (
                target_size[0] / best_component.shape[0], 
                target_size[1] / best_component.shape[1]
            )
            resized_component = zoom(best_component, scale_factors, order=1)
        else:
            resized_component = best_component.copy()
        
        pattern_2d = resized_component - np.mean(resized_component)
        norm = np.linalg.norm(pattern_2d)
        if norm > 0:
            pattern_2d = pattern_2d / norm
        
        patterns_2d.append(pattern_2d)
    
    return np.array(patterns_2d)


def create_2d_wavelet_pca(patterns_2d):
    if len(patterns_2d) == 0:
        return None, 0
    
    flattened_patterns = patterns_2d.reshape(patterns_2d.shape[0], -1)
    pca = PCA(n_components=1)
    pca.fit(flattened_patterns)
    principal_component = pca.components_[0]
    
    wavelet_2d = principal_component.reshape(patterns_2d[0].shape)
    wavelet_2d = wavelet_2d - np.mean(wavelet_2d)
    norm = np.linalg.norm(wavelet_2d)
    if norm > 0:
        wavelet_2d = wavelet_2d / norm
    
    explained_variance = pca.explained_variance_ratio_[0]
    
    return wavelet_2d, explained_variance


def visualize_and_save(original_images, processed_images, patterns_2d, 
                       wavelet_2d, variance, filenames, output_path):
    num_images_to_show = min(3, len(original_images))
    if num_images_to_show == 0:
        return
    
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle("Visualization of 2D Wavelet Generation Process (Parallel)", fontsize=16)
    
    for i in range(num_images_to_show):
        plt.subplot(4, 6, i + 1)
        plt.imshow(original_images[i], cmap='gray')
        plt.title(f'Original {i+1}\n{filenames[i][:15]}...', fontsize=8)
        plt.axis('off')
    
    for i in range(num_images_to_show):
        plt.subplot(4, 6, i + 4)
        plt.imshow(processed_images[i], cmap='gray')
        plt.title(f'Processed {i+1}', fontsize=8)
        plt.axis('off')
    
    for i in range(min(num_images_to_show, len(patterns_2d))):
        plt.subplot(4, 6, i + 7)
        plt.imshow(patterns_2d[i], cmap='RdBu_r')
        plt.title(f'2D Pattern {i+1}', fontsize=8)
        plt.axis('off')
    
    plt.subplot(4, 6, 10)
    im1 = plt.imshow(wavelet_2d, cmap='RdBu_r')
    plt.title(f'Final 2D Wavelet\nVariance: {variance:.1%}')
    plt.colorbar(im1, fraction=0.046, pad=0.04)
    
    plt.subplot(4, 6, 11)
    plt.contour(wavelet_2d, levels=8, cmap='RdBu_r')
    plt.title('Wavelet contours')
    plt.axis('equal')
    
    plt.subplot(4, 6, 12)
    center_row = wavelet_2d.shape[0] // 2
    center_col = wavelet_2d.shape[1] // 2
    plt.plot(wavelet_2d[center_row, :], 'b-', label='Horizontal profile', linewidth=2)
    plt.plot(wavelet_2d[:, center_col], 'r-', label='Vertical profile', linewidth=2)
    plt.title('Center profiles')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path + ".png", dpi=200, bbox_inches="tight")
    plt.close()


def load_single_intensity_folder(folder_path):

    return load_and_preprocess_images(folder_path)


def process_single_wavelet_intensity(args):
    """
    Process a single wavelet + intensity combination.

    Helper function for multiprocessing.
    
    Args:
        args: tuple (wavelet_type, intensity, folder_path, target_size, output_dir, size_params)
        
    Returns:
        dict: Processing result
    """
    wavelet_type, intensity, folder_path, target_size, output_dir, size_params = args
    
    try:
        width, height, width_offset, height_offset = size_params
        
        images, masks, filenames, original_images = load_and_preprocess_images(folder_path)
        
        if len(images) == 0:
            return {'success': False, 'wavelet': wavelet_type, 'intensity': intensity, 'error': 'No images found'}
        
        intensity_data = {
            'images': images,
            'masks': masks,
            'filenames': filenames,
            'original_images': original_images
        }
        
        dwt_results = apply_2d_dwt_with_masking(
            intensity_data['images'], 
            intensity_data['masks'], 
            wavelet=wavelet_type
        )
        
        patterns_2d = extract_2d_patterns_from_dwt(dwt_results, target_size)
        if patterns_2d.size == 0:
            return {'success': False, 'wavelet': wavelet_type, 'intensity': intensity, 'error': 'No patterns found'}
        
        wavelet_2d, variance_explained = create_2d_wavelet_pca(patterns_2d)
        if wavelet_2d is None:
            return {'success': False, 'wavelet': wavelet_type, 'intensity': intensity, 'error': 'PCA failed'}
        
        output_name = f"{wavelet_type}_{width}x{height}_{width_offset}_{height_offset}_{intensity}"
        output_path = os.path.join(output_dir, output_name)
        
        visualize_and_save(
            intensity_data['original_images'], 
            intensity_data['images'], 
            patterns_2d, 
            wavelet_2d, 
            variance_explained, 
            intensity_data['filenames'], 
            output_path
        )
        
        np.save(output_path + ".npy", wavelet_2d)
        
        return {
            'success': True, 
            'wavelet': wavelet_type, 
            'intensity': intensity, 
            'variance': variance_explained
        }
        
    except Exception as e:
        return {
            'success': False, 
            'wavelet': wavelet_type, 
            'intensity': intensity, 
            'error': str(e)
        }


def process_single_wavelet_all_intensities(args):

    wavelet_type, intensity_folders, target_size, output_dir, size_params = args
    
    try:
        width, height, width_offset, height_offset = size_params
        
        all_images = []
        all_masks = []
        all_filenames = []
        all_original_images = []
        
        with ThreadPoolExecutor(max_workers=min(len(intensity_folders), 8)) as executor:
            folder_paths = list(intensity_folders.values())
            results = executor.map(load_single_intensity_folder, folder_paths)
            
            for images, masks, filenames, original_images in results:
                all_images.extend(images)
                all_masks.extend(masks)
                all_filenames.extend(filenames)
                all_original_images.extend(original_images)
        
        if len(all_images) == 0:
            return {'success': False, 'wavelet': wavelet_type, 'error': 'No images found'}
        
        dwt_results = apply_2d_dwt_with_masking(all_images, all_masks, wavelet=wavelet_type)
        
        patterns_2d = extract_2d_patterns_from_dwt(dwt_results, target_size)
        if patterns_2d.size == 0:
            return {'success': False, 'wavelet': wavelet_type, 'error': 'No patterns found'}
        
        wavelet_2d, variance_explained = create_2d_wavelet_pca(patterns_2d)
        if wavelet_2d is None:
            return {'success': False, 'wavelet': wavelet_type, 'error': 'PCA failed'}
        
        output_name = f"{wavelet_type}_{width}x{height}_{width_offset}_{height_offset}"
        output_path = os.path.join(output_dir, output_name)
        
        visualize_and_save(
            all_original_images[:3],
            all_images[:3], 
            patterns_2d[:3], 
            wavelet_2d, 
            variance_explained, 
            all_filenames[:3], 
            output_path
        )
        
        np.save(output_path + ".npy", wavelet_2d)
        
        return {
            'success': True, 
            'wavelet': wavelet_type, 
            'variance': variance_explained,
            'num_images': len(all_images)
        }
        
    except Exception as e:
        return {
            'success': False, 
            'wavelet': wavelet_type, 
            'error': str(e)
        }


def process_size_group_parallel(size_time_window, data_dir, base_data_path, num_workers=None, mode='separate'):
    width, height, width_offset, height_offset = map(int, size_time_window.split('_'))
    folder_in = os.path.join(
        base_data_path, 
        f"{width}_{height}_{width_offset}_{height_offset}", 
        "metki", 
        "V_wave"
    )
    
    print(f"\n{'='*80}")
    print(f"PROCESSING SIZE: {width}x{height} ({width_offset}, {height_offset})")
    print(f"{'='*80}")
    
    print("\nScanning folders...")
    available_intensities = {}
    
    for i in range(0, 101, 10):
        folder_path = os.path.join(folder_in, str(i))
        if os.path.exists(folder_path):
            num_images = len([f for f in os.listdir(folder_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
            if num_images > 0:
                available_intensities[i] = folder_path
                print(f"   {i} dB: {num_images} images (path: {folder_path})")
    
    if not available_intensities:
        print("No available data")
        return
    
    print(f"\nFound {len(available_intensities)} intensity levels")
    
    all_wavelets = [ 
   "rbio1.5"
    
    ]
    
    skip_wavelets = [
        'cgau1', 'cgau2', 'cgau3', 'cgau4', 'cgau5', 'cgau6', 'cgau7', 'cgau8',  # Complex Gaussian
        'cmor',      # Complex Morlet
        'fbsp',      # Frequency B-Spline
        'gaus1', 'gaus2', 'gaus3', 'gaus4', 'gaus5', 'gaus6', 'gaus7', 'gaus8',  # Gaussian
        'mexh',      # Mexican Hat
        'morl',      # Morlet
        'shan'       # Shannon
    ]
    
    wavelet_types = [w for w in all_wavelets if w not in skip_wavelets]
    
    print(f"\n Wavelets to process: {len(wavelet_types)} (skipped {len(skip_wavelets)} continuous wavelets)")
    print("Continuous wavelets (cgau, cmor, fbsp, gaus, mexh, morl, shan) require cwt() instead of dwt2()")
    
    target_size = (width, height)
    size_params = (width, height, width_offset, height_offset)
    
    tasks = []
    if mode == 'combined':
        for wt in wavelet_types:
            output_dir = os.path.join(data_dir, f"dwt_{wt}_{width}x{height}_{width_offset}_{height_offset}")
            os.makedirs(output_dir, exist_ok=True)
            tasks.append((wt, available_intensities, target_size, output_dir, size_params))
        
        process_func = process_single_wavelet_all_intensities
        mode_desc = "ONE SHARED WAVELET FROM ALL INTENSITIES"
        
    else:  # mode == 'separate'
        for wt in wavelet_types:
            output_dir = os.path.join(data_dir, f"dwt_{wt}_{width}x{height}_{width_offset}_{height_offset}")
            os.makedirs(output_dir, exist_ok=True)
            for intensity, folder_path in available_intensities.items():
                tasks.append((wt, intensity, folder_path, target_size, output_dir, size_params))
        
        process_func = process_single_wavelet_intensity
        mode_desc = "SEPARATE WAVELET PER INTENSITY"
    
    if num_workers is None:
        num_workers = max(1, min(cpu_count() - 2, 16))  
    
    total_images = sum(len([f for f in os.listdir(fp) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) 
                      for fp in available_intensities.values())
    
    print(f"\n{'─'*80}")
    print(f"STARTING PARALLEL PROCESSING - {mode_desc}")
    print(f"   Number of tasks: {len(tasks)}")
    print(f"   Number of intensities: {len(available_intensities)}")
    print(f"   Total number of images: ~{total_images}")
    print(f"   Number of workers: {num_workers} (out of {cpu_count()} available CPU cores)")
    if mode == 'combined':
        print(f"   Each process: ThreadPool for parallel loading from {len(available_intensities)} folders")
    else:
        print("   Images are loaded in worker processes (memory saving)")
    print(f"{'─'*80}\n")
    
    start_time = time.time()
    
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_func, tasks)
    
    elapsed_time = time.time() - start_time
    
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    
    print(f"\n{'='*80}")
    print(f"PROCESSING SUMMARY: {width}x{height}")
    print(f"{'='*80}")
    print(f"   Success: {successful}/{len(results)}")
    print(f"   Errors: {failed}/{len(results)}")
    print(f"   Time: {elapsed_time:.1f}s ({elapsed_time/60:.1f} min)")
    print(f"   Speed: {len(results)/elapsed_time:.1f} variants/s")
    
    if failed > 0:
        print("\nFailed tasks:")
        for r in results:
            if not r['success']:
                if 'intensity' in r:
                    print(f"   - {r['wavelet']} @ {r['intensity']}dB: {r.get('error', 'Unknown')}")
                else:
                    print(f"   - {r['wavelet']}: {r.get('error', 'Unknown')}")
    
    if successful > 0 and mode == 'combined':
        print("\nSample results:")
        for r in [r for r in results if r['success']][:5]:
            print(f"   - {r['wavelet']}: {r['num_images']} images, variance={r['variance']:.1%}")


def main():
    parser = argparse.ArgumentParser(
                description='Generate 2D wavelet templates from ABR images (parallel)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
    separate  - One template per intensity (default)
    combined  - One shared template from all intensities

Examples:
    python dwt.py                    # separate mode (default)
    python dwt.py --mode combined    # one shared template
    python dwt.py --mode separate --workers 16
        """
    )
    parser.add_argument(
        '--mode', 
        choices=['separate', 'combined'], 
        default='separate',
        help='Mode: separate (one template per intensity) or combined (one shared template)'
    )
    parser.add_argument(
        '--workers', 
        type=int, 
        default=None,
        help='Number of worker processes (default: auto)'
    )
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    if args.mode == 'combined':
        data_dir = os.path.join(script_dir, "data_single_template_DWT")
    else:
        data_dir = os.path.join(script_dir, "data_multiple_templates_DWT")
    
    os.makedirs(data_dir, exist_ok=True)
    
    base_data_path = os.path.join("..", "..", "Data")
    
    size_time_windows = [
        "50_54_-25_-5",
        #"50_81_-25_-5" ,
        #"75_54_-25_-5", 
        #"75_81_-25_-5", 
        #"115_54_-40_-5",
        #"115_81_-40_-5"
    ]
    
    print(f"\n{'='*80}")
    print(f"MODE: {args.mode.upper()}")
    print(f"WORKERS: {args.workers if args.workers else 'auto'}")
    print(f"OUTPUT: {data_dir}")
    print(f"{'='*80}")
    
    total_start = time.time()
    
    for size_window in size_time_windows:
        process_size_group_parallel(
            size_window, 
            data_dir, 
            base_data_path, 
            num_workers=args.workers,
            mode=args.mode
        )
    
    total_elapsed = time.time() - total_start
    
    print(f"\n{'='*80}")
    print("ALL SIZES COMPLETED")
    print(f"{'='*80}")
    print(f"   Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
