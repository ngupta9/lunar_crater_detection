#!/usr/bin/env python3
"""
Lunar Crater Detection - Shared Utilities

This module contains shared functions and classes used across all scripts.
Includes crater-specific metrics, evaluation, and visualization tools.
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2

# ========================= CRATER-SPECIFIC METRICS =========================

class CraterMetrics:
    """Crater-specific evaluation metrics"""
    
    @staticmethod
    def calculate_iou(box1, box2):
        """
        Calculate IoU between two boxes in YOLO format [cx, cy, w, h]
        
        Args:
            box1: First box [x_center, y_center, width, height]
            box2: Second box [x_center, y_center, width, height]
        
        Returns:
            IoU value between 0 and 1
        """
        # Convert to xyxy format
        x1_min = box1[0] - box1[2]/2
        y1_min = box1[1] - box1[3]/2
        x1_max = box1[0] + box1[2]/2
        y1_max = box1[1] + box1[3]/2
        
        x2_min = box2[0] - box2[2]/2
        y2_min = box2[1] - box2[3]/2
        x2_max = box2[0] + box2[2]/2
        y2_max = box2[1] + box2[3]/2
        
        # Calculate intersection
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
            return 0.0
        
        inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
        box1_area = box1[2] * box1[3]
        box2_area = box2[2] * box2[3]
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    @staticmethod
    def calculate_diameter_accuracy(pred_box, gt_box, img_resolution_m_per_pixel=0.5):
        """
        Calculate diameter accuracy for crater detection
        
        Args:
            pred_box: Predicted box [x, y, w, h] in YOLO format
            gt_box: Ground truth box [x, y, w, h] in YOLO format
            img_resolution_m_per_pixel: Image resolution in meters/pixel
        
        Returns:
            Dictionary with diameter metrics
        """
        # Calculate diameters (average of width and height)
        pred_diameter_px = (pred_box[2] + pred_box[3]) / 2
        gt_diameter_px = (gt_box[2] + gt_box[3]) / 2
        
        # Convert to meters
        pred_diameter_m = pred_diameter_px * img_resolution_m_per_pixel
        gt_diameter_m = gt_diameter_px * img_resolution_m_per_pixel
        
        # Calculate error
        diameter_error = abs(pred_diameter_m - gt_diameter_m)
        diameter_error_percent = (diameter_error / gt_diameter_m) * 100 if gt_diameter_m > 0 else 0
        
        return {
            'pred_diameter_m': pred_diameter_m,
            'gt_diameter_m': gt_diameter_m,
            'diameter_error_m': diameter_error,
            'diameter_error_percent': diameter_error_percent
        }

# ========================= CRATER-SPECIFIC EVALUATION =========================

class CraterEvaluator:
    """Crater-specific evaluation metrics (diameter, location, etc.)"""
    
    def __init__(self, img_resolution_m_per_pixel=0.5):
        """
        Initialize evaluator with image resolution
        
        Args:
            img_resolution_m_per_pixel: Resolution in meters per pixel (default: 0.5 for LRO NAC)
        """
        self.img_resolution = img_resolution_m_per_pixel
    
    def evaluate_crater_metrics(self, predictions, ground_truths, iou_threshold=0.5):
        """
        Evaluate crater-specific metrics (NOT standard detection metrics)
        
        Args:
            predictions: List of YOLO Results objects
            ground_truths: List of ground truth boxes per image
            iou_threshold: IoU threshold for matching (default: 0.5)
        
        Returns:
            metrics: Dictionary with crater-specific metrics
        """
        total_matched = 0
        total_predictions = 0
        total_ground_truth = 0
        diameter_errors = []
        location_errors = []
        size_distribution = {'small': 0, 'medium': 0, 'large': 0}  # <10px, 10-50px, >50px
        
        for pred_result, gt_boxes in zip(predictions, ground_truths):
            total_ground_truth += len(gt_boxes)
            
            # Handle YOLO Results object
            if hasattr(pred_result, 'boxes') and pred_result.boxes is not None:
                pred_boxes_xyxy = pred_result.boxes.xyxy.cpu().numpy()
                pred_confs = pred_result.boxes.conf.cpu().numpy()
                img_shape = pred_result.orig_shape
                
                # Convert to normalized xywh format
                pred_boxes = []
                for box in pred_boxes_xyxy:
                    x1, y1, x2, y2 = box
                    x_center = (x1 + x2) / 2 / img_shape[1]
                    y_center = (y1 + y2) / 2 / img_shape[0]
                    width = (x2 - x1) / img_shape[1]
                    height = (y2 - y1) / img_shape[0]
                    pred_boxes.append([x_center, y_center, width, height])
                
                total_predictions += len(pred_boxes)
            else:
                continue
            
            # Match predictions to ground truth for crater-specific analysis
            gt_matched = [False] * len(gt_boxes)
            
            for pred_box in pred_boxes:
                best_iou = 0
                best_gt_idx = -1
                best_gt_box = None
                
                for j, gt_box in enumerate(gt_boxes):
                    if not gt_matched[j]:
                        iou = CraterMetrics.calculate_iou(pred_box, gt_box)
                        if iou > best_iou and iou >= iou_threshold:
                            best_iou = iou
                            best_gt_idx = j
                            best_gt_box = gt_box
                
                # For matched pairs, calculate crater-specific metrics
                if best_gt_idx >= 0:
                    gt_matched[best_gt_idx] = True
                    total_matched += 1
                    
                    # Diameter accuracy
                    diam_metrics = CraterMetrics.calculate_diameter_accuracy(
                        pred_box, best_gt_box, self.img_resolution
                    )
                    diameter_errors.append(diam_metrics['diameter_error_percent'])
                    
                    # Location accuracy
                    location_error_px = np.sqrt(
                        ((pred_box[0] - best_gt_box[0]) * 1000) ** 2 +
                        ((pred_box[1] - best_gt_box[1]) * 1000) ** 2
                    )
                    location_errors.append(location_error_px * self.img_resolution)
                    
                    # Size distribution
                    crater_diameter_px = (best_gt_box[2] + best_gt_box[3]) / 2 * 1000
                    if crater_diameter_px < 10:
                        size_distribution['small'] += 1
                    elif crater_diameter_px < 50:
                        size_distribution['medium'] += 1
                    else:
                        size_distribution['large'] += 1
        
        # Calculate summary statistics
        metrics = {
            # Basic counts (for reference)
            'total_matched': int(total_matched),
            'total_predictions': int(total_predictions),
            'total_ground_truth': int(total_ground_truth),
            
            # Crater-specific metrics
            'mean_diameter_error_percent': float(np.mean(diameter_errors)) if diameter_errors else 0.0,
            'std_diameter_error_percent': float(np.std(diameter_errors)) if diameter_errors else 0.0,
            
            'mean_location_error_m': float(np.mean(location_errors)) if location_errors else 0.0,
            'std_location_error_m': float(np.std(location_errors)) if location_errors else 0.0,
            
            # Size distribution of matched craters
            'matched_small_craters': size_distribution['small'],
            'matched_medium_craters': size_distribution['medium'],
            'matched_large_craters': size_distribution['large'],
            
            # Matching rate by size (useful for understanding model performance)
            'matching_rate': float(total_matched / total_ground_truth) if total_ground_truth > 0 else 0.0
        }
        
        return metrics
    
    def evaluate_model_on_dataset(self, model, dataset_path, split='val', 
                                 conf=0.25, iou_nms=0.2, max_det=1000):
        """
        Evaluate crater-specific metrics on a dataset split
        Note: For standard metrics (mAP, precision, recall), use YOLOv8's built-in validation
        
        Args:
            model: YOLO model
            dataset_path: Path to dataset
            split: Dataset split to evaluate ('val' or 'test')
            conf: Confidence threshold
            iou_nms: IoU threshold for NMS
            max_det: Maximum number of detections per image

        Returns:
            metrics: Dictionary with crater-specific metrics
        """
        
        dataset_path = Path(dataset_path)
        images_dir = dataset_path / split / 'images'
        labels_dir = dataset_path / split / 'labels'
        
        # Get all images
        image_files = list(images_dir.glob('*.png'))
        if not image_files:
            image_files = list(images_dir.glob('*.jpg'))
        
        all_predictions = []
        all_ground_truths = []
        
        # Process each image
        for img_path in image_files:
            # Get predictions
            results = model.predict(str(img_path), conf=conf, iou=iou_nms, verbose=False,
                                    max_det=max_det)
            
            # Load ground truth
            label_path = labels_dir / f"{img_path.stem}.txt"
            gt_boxes = []
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            gt_boxes.append([float(parts[1]), float(parts[2]), 
                                          float(parts[3]), float(parts[4])])
            
            all_predictions.append(results[0] if results else None)
            all_ground_truths.append(gt_boxes)
        
        # Evaluate crater-specific metrics
        metrics = self.evaluate_crater_metrics(all_predictions, all_ground_truths)
        metrics['num_images'] = len(image_files)
        metrics['dataset_split'] = split
        metrics['conf_threshold'] = conf
        metrics['iou_nms'] = iou_nms
        
        return metrics
    
    def print_crater_metrics(self, metrics, title="Crater-Specific Metrics"):
        """
        Pretty print crater-specific metrics
        
        Args:
            metrics: Dictionary of metrics
            title: Title to display
        """
        print(f"\n🎯 {title}")
        print("=" * 50)
        
        print(f"📊 Matching Statistics:")
        print(f"   Matched Craters: {metrics['total_matched']}/{metrics['total_ground_truth']}")
        print(f"   Matching Rate: {metrics['matching_rate']:.1%}")
        
        if metrics.get('mean_diameter_error_percent', 0) > 0:
            print(f"\n📏 Crater Size Accuracy:")
            print(f"   Mean Diameter Error: {metrics['mean_diameter_error_percent']:.1f}%")
            print(f"   Std Diameter Error: {metrics['std_diameter_error_percent']:.1f}%")
            
        if metrics.get('mean_location_error_m', 0) > 0:
            print(f"\n📍 Location Accuracy:")
            print(f"   Mean Location Error: {metrics['mean_location_error_m']:.1f}m")
            print(f"   Std Location Error: {metrics['std_location_error_m']:.1f}m")
        
        print(f"\n📐 Size Distribution (matched):")
        print(f"   Small (<10px): {metrics.get('matched_small_craters', 0)}")
        print(f"   Medium (10-50px): {metrics.get('matched_medium_craters', 0)}")
        print(f"   Large (>50px): {metrics.get('matched_large_craters', 0)}")

# ======================== CRATER-SPECIFIC VISUALIZATION =========================

class CraterVisualizer:
    """Visualization utilities for crater detection"""
    
    @staticmethod
    def visualize_predictions(model, image_paths, save_path=None, 
                            conf=0.25, iou=0.2, max_det=1000,
                            show_ground_truth=False, label_dir=None,
                            grid_shape=None):
        """
        Create visualization grid of model predictions
        
        Args:
            model: YOLO model (can be None to only show GT)
            image_paths: List of image paths
            save_path: Where to save visualization
            conf: Confidence threshold
            iou: IoU threshold for NMS
            max_det: Maximum detections
            show_ground_truth: Whether to show GT annotations
            label_dir: Directory containing label files (if showing GT)
            grid_shape: Tuple of (rows, cols) for grid layout, e.g., (2, 2)
        
        Returns:
            Figure object
        """
        
        num_images = len(image_paths)

        fig, axes = plt.subplots(grid_shape[0], grid_shape[1], 
                                 figsize=(8*grid_shape[1], 8*grid_shape[0]))
        axes = axes.flatten()
        
        for idx, img_path in enumerate(image_paths):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            
            # Load and display image
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            img_h, img_w = img_rgb.shape[:2]
            
            pred_count = 0
            gt_count = 0
            
            # Draw ground truth if requested
            if show_ground_truth and label_dir:
                label_path = Path(label_dir) / f"{Path(img_path).stem}.txt"
                if label_path.exists():
                    gt_boxes = []
                    with open(label_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                gt_boxes.append([float(x) for x in parts[1:5]])

                    # Draw circles (better for craters)
                    for gt_box in gt_boxes:
                        x_center, y_center, width, height = gt_box
                        x_center_px = x_center * img_w
                        y_center_px = y_center * img_h
                        radius = (width * img_w + height * img_h) / 4
                        
                        circle = patches.Circle(
                            (x_center_px, y_center_px), radius,
                            fill=False, color='lime', linewidth=1.5, alpha=0.6
                        )
                        ax.add_patch(circle)
                    
                    gt_count = len(gt_boxes)
            
            # Draw predictions if model is provided
            if model is not None:
                results = model.predict(
                    str(img_path), conf=conf, iou=iou, 
                    verbose=False, max_det=max_det
                )
                
                # Draw ALL predictions as red rectangles
                if results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    
                    for box, conf_score in zip(boxes, confs):
                        x1, y1, x2, y2 = box
                        width = x2 - x1
                        height = y2 - y1
                        
                        rect = patches.Rectangle((x1, y1), width, height,
                                        fill=False, color='red', linewidth=1, alpha=0.7)
                        ax.add_patch(rect)
                        pred_count = len(boxes)
            
            # Set title
            if model is None:
                title = f"{Path(img_path).name}\nAnnotations: {gt_count}"
            elif show_ground_truth:
                title = f"{Path(img_path).name}\nGT: {gt_count}, Pred: {pred_count}"
            else:
                title = f"{Path(img_path).name}\nDetections: {pred_count}"
                
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        
        # Hide unused subplots
        for idx in range(num_images, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        # Title based on what's being shown
        if model is None and show_ground_truth:
            fig.suptitle("Dataset Annotations", fontsize=14, y=1.02)
        elif show_ground_truth:
            fig.suptitle("Test Results: Green=Ground Truth, Red=Predictions", fontsize=14, y=1.02)
        else:
            fig.suptitle("Model Predictions", fontsize=14, y=1.02)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualization saved to: {save_path}")
        
        plt.close()  # Close figure to free memory
        
        return fig
    
    @staticmethod
    def create_performance_plots(yolo_metrics, crater_metrics, save_path=None):
        """
        Create comprehensive performance visualization plots
        
        Args:
            yolo_metrics: Dictionary with YOLOv8 metrics (precision, recall, f1, map50, map50_95)
            crater_metrics: Dictionary with crater-specific metrics from CraterEvaluator
            save_path: Where to save the plot
        
        Returns:
            Figure object
        """
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        
        # 1. YOLOv8 Detection Metrics
        ax1 = plt.subplot(2, 3, 1)
        metrics_data = {
            'Precision': yolo_metrics.get('precision', 0),
            'Recall': yolo_metrics.get('recall', 0),
            'F1': yolo_metrics.get('f1', 0),
            'mAP50': yolo_metrics.get('map50', 0),
            'mAP50-95': yolo_metrics.get('map50_95', 0)
        }
        bars = ax1.bar(metrics_data.keys(), metrics_data.values(), color='steelblue', alpha=0.7)
        ax1.set_ylim([0, 1])
        ax1.set_title('YOLOv8 Detection Metrics')
        ax1.set_ylabel('Score')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Confusion Matrix Style Plot (TP/FP/FN distribution)
        ax2 = plt.subplot(2, 3, 2)
        confusion_data = {
            'Matched\n(TP)': crater_metrics.get('total_matched', 0),
            'False\nPositives': crater_metrics.get('total_predictions', 0) - crater_metrics.get('total_matched', 0),
            'Missed\n(FN)': crater_metrics.get('total_ground_truth', 0) - crater_metrics.get('total_matched', 0)
        }
        colors = ['green', 'orange', 'red']
        bars = ax2.bar(confusion_data.keys(), confusion_data.values(), color=colors, alpha=0.7)
        ax2.set_title('Detection Distribution')
        ax2.set_ylabel('Count')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar, val in zip(bars, confusion_data.values()):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(confusion_data.values())*0.01,
                    str(int(val)), ha='center', va='bottom', fontweight='bold')
        
        # 3. Size Distribution of Detections
        ax3 = plt.subplot(2, 3, 3)
        size_data = {
            'Small\n(<10px)': crater_metrics.get('matched_small_craters', 0),
            'Medium\n(10-50px)': crater_metrics.get('matched_medium_craters', 0),
            'Large\n(>50px)': crater_metrics.get('matched_large_craters', 0)
        }
        # Only create pie chart if there are matched craters
        if sum(size_data.values()) > 0:
            ax3.pie(size_data.values(), labels=size_data.keys(), autopct='%1.0f%%',
                    colors=['lightcoral', 'lightskyblue', 'lightgreen'])
        else:
            ax3.text(0.5, 0.5, 'No matched craters', ha='center', va='center')
        ax3.set_title('Matched Craters by Size')
        
        # 4. Matching Rate Gauge
        ax4 = plt.subplot(2, 3, 4)
        matching_rate = crater_metrics.get('matching_rate', 0) * 100
        ax4.barh(['Matched', 'Unmatched'], 
                [matching_rate, 100 - matching_rate],
                color=['green', 'gray'], alpha=0.7)
        ax4.set_xlim([0, 100])
        ax4.set_xlabel('Percentage')
        ax4.set_title(f'Overall Matching Rate: {matching_rate:.1f}%')
        ax4.grid(True, alpha=0.3, axis='x')
        
        # 5. Crater Measurement Accuracy
        ax5 = plt.subplot(2, 3, 5)
        if crater_metrics.get('mean_diameter_error_percent', 0) > 0:
            diameter_mean = crater_metrics.get('mean_diameter_error_percent', 0)
            diameter_std = crater_metrics.get('std_diameter_error_percent', 0)
            location_mean = crater_metrics.get('mean_location_error_m', 0)
            location_std = crater_metrics.get('std_location_error_m', 0)
            
            error_types = ['Diameter\nError (%)', 'Location\nError (m)']
            means = [diameter_mean, location_mean]
            stds = [diameter_std, location_std]
            
            x = np.arange(len(error_types))
            bars = ax5.bar(x, means, yerr=stds, capsize=5, color='coral', alpha=0.7)
            ax5.set_xticks(x)
            ax5.set_xticklabels(error_types)
            ax5.set_title('Measurement Accuracy (mean ± std)')
            ax5.set_ylabel('Error')
            ax5.grid(True, alpha=0.3, axis='y')
            
            # Add values
            for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
                ax5.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.5,
                        f'{mean:.1f}±{std:.1f}', ha='center', va='bottom', fontsize=9)
        else:
            ax5.text(0.5, 0.5, 'No measurement data available', 
                    ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Measurement Accuracy')
        
        # 6. Summary Statistics Table
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('tight')
        ax6.axis('off')
        
        summary_data = [
            ['Metric', 'Value'],
            ['Images', f"{crater_metrics.get('num_images', 'N/A')}"],
            ['Total Ground Truth', f"{crater_metrics.get('total_ground_truth', 0):,}"],
            ['Total Predictions', f"{crater_metrics.get('total_predictions', 0):,}"],
            ['Matched Craters', f"{crater_metrics.get('total_matched', 0):,}"],
            ['Matching Rate', f"{crater_metrics.get('matching_rate', 0):.1%}"],
            ['YOLOv8 mAP50', f"{yolo_metrics.get('map50', 0):.3f}"],
            ['YOLOv8 mAP50-95', f"{yolo_metrics.get('map50_95', 0):.3f}"]
        ]
        
        # Add dataset split if available
        if 'dataset_split' in crater_metrics:
            summary_data.insert(1, ['Dataset Split', crater_metrics['dataset_split'].title()])
        
        table = ax6.table(cellText=summary_data, cellLoc='left', loc='center',
                        colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Style the header
        for i in range(2):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax6.set_title('Summary Statistics', fontsize=12, pad=20)
        
        plt.suptitle('Comprehensive Performance Analysis', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Performance plots saved to: {save_path}")
        
        plt.close()  # Close figure to free memory
        
        return fig
    