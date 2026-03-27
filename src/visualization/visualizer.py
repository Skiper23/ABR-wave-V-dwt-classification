import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ResultVisualizer:
   
    def __init__(self, config=None):
        from src.config.config_manager import get_config
        self.config = config or get_config()
        
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        self.intensity_levels = list(range(10, 110, 10))
    
    def _show_plot_if_enabled(self):
        if getattr(self.config, 'visualization_show_interactive', False):
            plt.show()
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Path = None,
        title: str = "Confusion matrix",
        labels: List[str] = None
    ):
        
        if labels is None:
            labels = ['No Wave V', 'Wave V present']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )
        
        ax.set_xlabel('Prediction')
        ax.set_ylabel('Ground truth')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved: {save_path}")
        
        self._show_plot_if_enabled()
        plt.close()
    
    def plot_intensity_error_matrix_10x10(
        self,
        y_true_intensities: np.ndarray,
        y_pred_intensities: np.ndarray,
        save_path: Path = None,
        title: str = "Classifier error matrix 10×10"
    ):
        intensity_matrix = np.zeros((10, 10), dtype=int)
        
        intensity_to_idx = {intensity: idx for idx, intensity in enumerate(self.intensity_levels)}
        
        for true_int, pred_int in zip(y_true_intensities, y_pred_intensities):
            if true_int in intensity_to_idx and pred_int in intensity_to_idx:
                true_idx = intensity_to_idx[true_int]
                pred_idx = intensity_to_idx[pred_int]
                intensity_matrix[true_idx, pred_idx] += 1
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            intensity_matrix,
            annot=True,
            fmt='d',
            cmap='YlOrRd',
            xticklabels=[f'{i} dB' for i in self.intensity_levels],
            yticklabels=[f'{i} dB' for i in self.intensity_levels],
            ax=ax,
            cbar_kws={'label': 'Number of cases'}
        )
        
        for i in range(10):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, 
                                      edgecolor='green', lw=3))
        
        ax.set_xlabel('Predicted intensity of the last Wave V', fontsize=12, fontweight='bold')
        ax.set_ylabel('True intensity of the last Wave V', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        accuracy = np.trace(intensity_matrix) / np.sum(intensity_matrix) if np.sum(intensity_matrix) > 0 else 0
        total_samples = np.sum(intensity_matrix)
        
        textstr = f'Accuracy (diagonal): {accuracy:.2%}\n'
        textstr += f'Total samples: {total_samples}'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved 10×10 error matrix: {save_path}")
        
        self._show_plot_if_enabled()
        plt.close()
        
        stats = {
            'matrix': intensity_matrix,
            'accuracy': accuracy,
            'total_samples': int(total_samples),
            'correct_predictions': int(np.trace(intensity_matrix)),
            'off_by_10dB': self._count_tolerance(intensity_matrix, 1),
            'off_by_20dB': self._count_tolerance(intensity_matrix, 2),
        }
        
        return stats
    
    def _count_tolerance(self, matrix: np.ndarray, steps: int) -> int:
        """
        Count cases within +-steps bins (+-10*steps dB).
        
        Args:
            matrix: 10x10 matrix
            steps: Number of bins (1 = +-10 dB, 2 = +-20 dB)
        
        Returns:
            Number of cases w tolerancji
        """
        count = 0
        n = matrix.shape[0]
        
        for i in range(n):
            for j in range(max(0, i - steps), min(n, i + steps + 1)):
                count += matrix[i, j]
        
        return int(count)
    
    def plot_intensity_error_distribution(
        self,
        y_true_intensities: np.ndarray,
        y_pred_intensities: np.ndarray,
        save_path: Path = None
    ):
        """
        Visualize classifier error distribution (difference in dB).
        
        Args:
            y_true_intensities: True intensities
            y_pred_intensities: Predicted intensities
            save_path: Output path
        """
        
        errors = y_pred_intensities - y_true_intensities
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1 = axes[0]
        ax1.hist(errors, bins=np.arange(-100, 110, 10), 
                edgecolor='black', alpha=0.7, color='coral')
        ax1.axvline(0, color='green', linestyle='--', linewidth=2, 
                   label='No error')
        ax1.set_xlabel('Prediction error [dB]')
        ax1.set_ylabel('Number of cases')
        ax1.set_title('Classifier error distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        
        textstr = f'MAE: {mae:.1f} dB\nRMSE: {rmse:.1f} dB'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, 
                fontsize=10, verticalalignment='top', bbox=props)
        
        ax2 = axes[1]
        
        errors_per_intensity = {}
        for intensity in self.intensity_levels:
            mask = y_true_intensities == intensity
            if mask.any():
                errors_per_intensity[intensity] = errors[mask]
        
        if errors_per_intensity:
            positions = list(errors_per_intensity.keys())
            data = list(errors_per_intensity.values())
            
            bp = ax2.boxplot(data, positions=positions, widths=7,
                            patch_artist=True, showmeans=True)
            
            for patch in bp['boxes']:
                patch.set_facecolor('lightblue')
            
            ax2.axhline(0, color='green', linestyle='--', linewidth=2)
            ax2.set_xlabel('True intensity [dB]')
            ax2.set_ylabel('Prediction error [dB]')
            ax2.set_title('Errors by intensity')
            ax2.grid(True, alpha=0.3, axis='y')
            ax2.set_xticks(self.intensity_levels)
            ax2.set_xticklabels([f'{i}' for i in self.intensity_levels])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved error distribution: {save_path}")
        
        self._show_plot_if_enabled()
        plt.close()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        save_path: Path = None
    ):
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve - Wave V Detection')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curve: {save_path}")
        
        self._show_plot_if_enabled()
        plt.close()
    
    def create_comprehensive_report(
        self,
        results: Dict[str, Any],
        metadata: pd.DataFrame,
        save_dir: Path
    ):
        save_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Generating complete report in: {save_dir}")
        
        cm_binary = confusion_matrix(
            results['y_test'], 
            results['y_pred']
        )
        self.plot_confusion_matrix(
            cm_binary,
            save_path=save_dir / "confusion_matrix_binary.png",
            title="Confusion matrix - klasyfikacja binarna"
        )
        
        y_true_intensities = metadata['true_intensity'].values
        y_pred_intensities = metadata['pred_intensity'].values

        intensity_stats = self.plot_intensity_error_matrix_10x10(
            y_true_intensities,
            y_pred_intensities,
            save_path=save_dir / "intensity_error_matrix_10x10.png"
        )
        
        self.plot_intensity_error_distribution(
            y_true_intensities,
            y_pred_intensities,
            save_path=save_dir / "error_distribution.png"
        )
        
        if 'y_proba' in results:
            self.plot_roc_curve(
                results['y_test'],
                results['y_proba'],
                save_path=save_dir / "roc_curve.png"
            )
        
        self._save_metrics_report(
            results,
            intensity_stats,
            save_dir / "metrics_report.txt"
        )
        
        metadata.to_csv(save_dir / "detailed_results.csv", index=False)
        logger.info(f"Saved detailed results: {save_dir / 'detailed_results.csv'}")
        
        logger.info("Complete report generated.")
    
    def _save_metrics_report(
        self,
        results: Dict[str, Any],
        intensity_stats: Dict[str, Any],
        save_path: Path
    ):
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("WAVE V CLASSIFICATION REPORT IN ABR\n")
            f.write("="*80 + "\n\n")
            
            f.write("OVERALL BINARY CLASSIFICATION METRICS\n")
            f.write("-"*80 + "\n")
            f.write(f"Accuracy:     {results['accuracy']:.4f}\n")
            f.write(f"Precision:    {results.get('precision', 0):.4f}\n")
            f.write(f"Recall:       {results.get('recall', 0):.4f}\n")
            f.write(f"F1-Score:     {results.get('f1_score', 0):.4f}\n")
            f.write(f"Sensitivity:  {results.get('sensitivity', 0):.4f}\n")
            f.write(f"Specificity:  {results.get('specificity', 0):.4f}\n")
            f.write(f"ROC-AUC:      {results.get('roc_auc', 0):.4f}\n\n")
            
            f.write("METRICS BY INTENSITY\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Intensity':<12} {'Accuracy':<12} {'Sensitivity':<12} {'Specificity':<12}\n")
            f.write("-"*80 + "\n")
            
            
            f.write("\n")
            
            f.write("INTENSITY ERROR ANALYSIS (10x10 MATRIX)\n")
            f.write("-"*80 + "\n")
            f.write(f"Accuracy (exact match):      {intensity_stats['accuracy']:.2%}\n")
            f.write(f"Total samples:          {intensity_stats['total_samples']}\n")
            f.write(f"Correct predictions:            {intensity_stats['correct_predictions']}\n")
            f.write(f"Tolerance +-10 dB:             {intensity_stats['off_by_10dB']} "
                   f"({intensity_stats['off_by_10dB']/intensity_stats['total_samples']*100:.1f}%)\n")
            f.write(f"Tolerance +-20 dB:             {intensity_stats['off_by_20dB']} "
                   f"({intensity_stats['off_by_20dB']/intensity_stats['total_samples']*100:.1f}%)\n")
            
            f.write("\n" + "="*80 + "\n")
        
        logger.info(f"Saved metrics report: {save_path}")

    def plot_prediction_example(
        self,
        image: np.ndarray,
        prediction: Dict[str, Any],
        correlations: Dict[int, float],
        save_path: Path = None,
        intensity: int = None,
        has_wave_v: bool = None,
    ):
        """
        Visualize an example prediction for a single image.
        
        Args:
            image: Input image (640x640)
            prediction: Dict with keys: wave_v_present, probability
            correlations: Dict {intensity: correlation_value}
            save_path: Output path
            intensity: Image intensity (e.g. 50 dB)
            has_wave_v: Ground-truth value (whether Wave V is present)
        """
    
        try:
            fig = plt.subplots(figsize=(14, 6))
            
            ax1 = plt.subplot(1, 2, 1)
            ax1.imshow(image, cmap='gray')
            
            title_parts = []
            
            if intensity is not None:
                title_parts.append(f"Image: {intensity} dB")
            
            if has_wave_v is not None:
                real_status = "Wave V PRESENT" if has_wave_v else "No Wave V"
                title_parts.append(f"Ground truth: {real_status}")
            
            if prediction:
                wave_v = prediction.get("wave_v_present", False)
                prob = prediction.get("probability", 0.0)
                pred_status = "Wave V PRESENT" if wave_v else "No Wave V"
                title_parts.append(f"Prediction: {pred_status} ({prob:.2%})")
            
            title = "\n".join(title_parts) if title_parts else "Prediction example"
            ax1.set_title(title, fontsize=11, fontweight='bold')
            ax1.axis('off')
            
            ax2 = plt.subplot(1, 2, 2)
            
            if correlations and len(correlations) > 0:
                intensities = sorted(correlations.keys())
                corr_values = [correlations[i] for i in intensities]
                
                bars = ax2.bar(range(len(intensities)), corr_values, 
                            color='steelblue', edgecolor='black', alpha=0.7)
                
                ax2.set_xticks(range(len(intensities)))
                ax2.set_xticklabels([f'{i}' for i in intensities], rotation=45)
                ax2.set_xlabel('Intensity [dB]', fontsize=11, fontweight='bold')
                ax2.set_ylabel('Correlation', fontsize=11, fontweight='bold')
                ax2.set_title('Similarity to templates', fontsize=11, fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='y')
                
                if corr_values:
                    max_idx = np.argmax(corr_values)
                    bars[max_idx].set_color('darkred')
                    best_intensity = intensities[max_idx]
                    ax2.text(max_idx, corr_values[max_idx], 
                            f'{best_intensity} dB', 
                            ha='center', va='bottom', fontweight='bold', fontsize=10)
            else:
                ax2.text(0.5, 0.5, 'No correlation data',
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize=12,
                        color='gray',
                        transform=ax2.transAxes)
                ax2.axis('off')
            
            plt.tight_layout()
            
            if save_path:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Saved prediction example: {save_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error while creating example visualization: {e}")
            plt.close()

def create_metadata_from_results(
    image_names: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_intensities: np.ndarray,
    pred_intensities: np.ndarray
) -> pd.DataFrame:
    """
    Create a DataFrame with metadata for analysis.
    
    Args:
        image_names: Image names
        true_intensities: True intensities
        pred_intensities: Predicted intensities
    
    Returns:
        DataFrame with metadata
    """
    
    metadata = pd.DataFrame({
        'image_name': image_names,
        'true_intensity': true_intensities,
        'pred_intensity': pred_intensities,
        'intensity_error': pred_intensities - true_intensities
    })
    
    return metadata

