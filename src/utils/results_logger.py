from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score
)


class ResultsLogger:
    """
    Class for formatting and saving experiment results to TXT files.
    
    Saves:
    - SVM parameters (C, gamma, kernel, class_weight)
    - Path to the wavelet folder
    - Prediction metrics (accuracy, precision, recall, F1, sensitivity, specificity, ROC-AUC)
    - Binary confusion matrix (2x2)
    - Full per-intensity confusion matrix with all values
    - Accuracy summary for tolerance margins: ±0, ±10, ±20, ±30 dB
    - Distribution of prediction errors in dB ranges
    """
    
    def __init__(self, output_dir: Path):
        """
        Args:
            output_dir: directory where result files are saved
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def log_experiment_results(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_true_intensity: np.ndarray,
        y_pred_intensity: np.ndarray,
        svm_params: Dict,
        wavelets_folder: str,
        experiment_name: str = "experiment",
        additional_info: Optional[Dict] = None
    ) -> Path:
        """
        Save full experiment results to a TXT file.
        
        Args:
            y_true: true binary labels (0/1)
            y_pred: predicted binary labels (0/1)
            y_true_intensity: true intensities (dB)
            y_pred_intensity: predicted intensities (dB)
            svm_params: dictionary of SVM parameters (C, gamma, kernel, class_weight)
            wavelets_folder: path to wavelet folder (string or Path)
            experiment_name: experiment name (for filename)
            additional_info: extra information to include
        
        Returns:
            Path: path to the saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        from pathlib import Path as PathLib
        if isinstance(wavelets_folder, (PathLib, Path)):
            wavelet_name = wavelets_folder.name
        else:
            wavelet_name = PathLib(wavelets_folder).name
        
        wavelet_name_clean = wavelet_name.removeprefix("dwt_")
        
        filename = f"evaluation_{wavelet_name_clean}_{timestamp}.txt"
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"EXPERIMENT RESULTS REPORT: {wavelet_name}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

            
            f.write("SVM PARAMETERS\n")
            for param, value in svm_params.items():
                f.write(f"  {param:20s}: {value}\n")
            f.write("\n")
            
            f.write("WAVELETS\n")
            f.write(f"  Folder: {wavelets_folder}\n")
            f.write("\n")
            
            if additional_info:
                for key, value in additional_info.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            f.write("BINARY CLASSIFICATION (PER PATIENT - WAVE V PRESENCE)\n")
            self._write_binary_metrics(f, y_true, y_pred)
            f.write("\n")
            
            self._write_binary_confusion_matrix(f, y_true, y_pred)
            f.write("\n")
            
            f.write("HEARING THRESHOLD CONFUSION MATRIX (PER PATIENT)\n")
            f.write("  Hearing threshold = minimum intensity where Wave V is detected\n")
            self._write_complete_intensity_confusion_matrix(
                f, y_true_intensity, y_pred_intensity
            )
            f.write("\n")
            
            f.write("HEARING THRESHOLD PREDICTION STATISTICS (10 dB MARGINS)\n")
            self._write_tolerance_statistics_summary(
                f, y_true_intensity, y_pred_intensity
            )
            f.write("\n")
        
        return filepath
    
    def _write_binary_metrics(self, f, y_true: np.ndarray, y_pred: np.ndarray):
        """Write binary metrics (accuracy, precision, recall, F1, etc.)."""
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        try:
            roc_auc = roc_auc_score(y_true, y_pred)
        except:
            roc_auc = None
        
        f.write(f"  Accuracy     : {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"  Precision    : {precision:.4f} ({precision*100:.2f}%)\n")
        f.write(f"  Recall       : {recall:.4f} ({recall*100:.2f}%)\n")
        f.write(f"  F1-Score     : {f1:.4f}\n")
        f.write(f"  Sensitivity  : {sensitivity:.4f} ({sensitivity*100:.2f}%)\n")
        f.write(f"  Specificity  : {specificity:.4f} ({specificity*100:.2f}%)\n")
        if roc_auc is not None:
            f.write(f"  ROC-AUC      : {roc_auc:.4f}\n")
        
        f.write(f"\n  TP: {tp:4d}  |  FP: {fp:4d}\n")
        f.write(f"  FN: {fn:4d}  |  TN: {tn:4d}\n")
    
    def _write_binary_confusion_matrix(self, f, y_true: np.ndarray, y_pred: np.ndarray):
        """Write formatted 2x2 binary confusion matrix."""
        
        cm = confusion_matrix(y_true, y_pred)
        
        f.write("                    Prediction\n")
        f.write("                 No V    |  Wave V\n")
        f.write("              -----------+-----------\n")
        
        f.write(f"  No V        |   {cm[0,0]:5d}   |   {cm[0,1]:5d}   |\n")
        f.write("  Ground truth-----------+-----------\n")
        f.write(f"  Wave V      |   {cm[1,0]:5d}   |   {cm[1,1]:5d}   |\n")
        f.write("              -----------+-----------\n")

    
    def _write_complete_intensity_confusion_matrix(
        self,
        f,
        y_true_intensity: np.ndarray,
        y_pred_intensity: np.ndarray
    ):
        """
        Write complete per-intensity confusion matrix with all values.
        """
        
        all_intensities = np.unique(np.concatenate([y_true_intensity, y_pred_intensity]))
        all_intensities = np.sort(all_intensities)
        
        intensity_to_idx = {int(intensity): i for i, intensity in enumerate(all_intensities)}
        n_intensities = len(all_intensities)
        
        cm = np.zeros((n_intensities, n_intensities), dtype=int)
        
        for true_int, pred_int in zip(y_true_intensity, y_pred_intensity):
            true_idx = intensity_to_idx[int(true_int)]
            pred_idx = intensity_to_idx[int(pred_int)]
            cm[true_idx, pred_idx] += 1
        
        f.write("  True intensities (rows) vs Predicted intensities (columns)\n\n")
        
        max_val = cm.max()
        col_width = max(5, len(str(max_val)) + 1)
        
        header = " " * 10 + "|"
        for intensity in all_intensities:
            header += f"{int(intensity):>{col_width}d} "
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        
        for i, true_intensity in enumerate(all_intensities):
            row = f"  {int(true_intensity):4d} dB  |"
            for j, pred_intensity in enumerate(all_intensities):
                value = cm[i, j]
                if value > 0:
                    row += f"{value:>{col_width}d} "
                else:
                    row += " " * (col_width + 1)
            f.write(row + "\n")
        
        f.write("\n")
        
        total_samples = cm.sum()
        
        exact_correct = np.diag(cm).sum()
        margin_10_correct = 0
        margin_20_correct = 0
        
        for i in range(n_intensities):
            for j in range(n_intensities):
                diff = abs(all_intensities[i] - all_intensities[j])
                if diff <= 10:
                    margin_10_correct += cm[i, j]
                if diff <= 20:
                    margin_20_correct += cm[i, j]
        
        f.write(f"  Matrix summary:\n")
        f.write(f"    Total samples            : {total_samples}\n")
        f.write(f"    Exact (±0 dB)            : {exact_correct:4d} ({exact_correct/total_samples*100:5.2f}%)\n")
        f.write(f"    Within ±10 dB            : {margin_10_correct:4d} ({margin_10_correct/total_samples*100:5.2f}%)\n")
        f.write(f"    Within ±20 dB            : {margin_20_correct:4d} ({margin_20_correct/total_samples*100:5.2f}%)\n")
    def _write_tolerance_statistics_summary(
        self,
        f,
        y_true_intensity: np.ndarray,
        y_pred_intensity: np.ndarray
    ):
        """
        Write summary table with statistics for 10 dB margins.
        """
        
        errors = np.abs(y_true_intensity - y_pred_intensity)
        total = len(y_true_intensity)
        
        tolerances = [0, 10, 20, 30]
        
        f.write("  ┌" + "─" * 78 + "┐\n")
        f.write("  │ Margin    │  Correct   │  Accuracy  │  MAE (dB)  │  Median (dB)   │ Max (dB)  │\n")
        f.write("  ├" + "─" * 78 + "┤\n")
        
        for tol in tolerances:
            within = np.sum(errors <= tol)
            accuracy = within / total if total > 0 else 0
            mae = np.mean(errors[errors <= tol]) if within > 0 else 0
            median = np.median(errors[errors <= tol]) if within > 0 else 0
            max_err = errors[errors <= tol].max() if within > 0 else 0
            
            f.write(f"  │  ±{tol:2d} dB   │ {within:4d}/{total:4d} │   {accuracy:6.2%}   │   {mae:6.2f}   │     {median:6.2f}     │   {max_err:6.2f}  │\n")
        
        f.write("  └" + "─" * 78 + "┘\n")
        
        f.write(f"\n  Statistics for all hearing-threshold predictions:\n")
        f.write(f"    Number of patients      : {total}\n")
        f.write(f"    Mean absolute error     : {np.mean(errors):6.2f} dB\n")
        f.write(f"    Standard deviation      : {np.std(errors):6.2f} dB\n")
        f.write(f"    Median error            : {np.median(errors):6.2f} dB\n")
        f.write(f"    Minimum error           : {errors.min():6.2f} dB\n")
        f.write(f"    Maximum error           : {errors.max():6.2f} dB\n")
        
        f.write(f"\n  Error distribution by ranges (10 dB bins):\n")
        ranges = [(0, 0), (1, 10), (11, 20), (21, 30), (31, float('inf'))]
        
        for low, high in ranges:
            if high == float('inf'):
                count = np.sum(errors > low)
                if count > 0:
                    f.write(f"    > {low:2d} dB          : {count:4d} ({count/total*100:5.2f}%)\n")
            else:
                count = np.sum((errors >= low) & (errors <= high))
                if count > 0:
                    label = f"{low:2d} dB" if low == high else f"{low:2d}-{high:2d} dB"
                    f.write(f"    {label:13s} : {count:4d} ({count/total*100:5.2f}%)\n")