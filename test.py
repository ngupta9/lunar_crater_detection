#!/usr/bin/env python3
"""
Lunar Crater Detection - Comprehensive Model Testing Script

This script evaluates a YOLOv8 model for lunar crater detection on a test dataset.
Crater-specific metrics and visualizations are included to assess model performance.

Usage:
    python test.py --model runs/.../weights/best.pt --visualize
"""

import os
import argparse
from pathlib import Path
from ultralytics import YOLO
import time
import json
from datetime import datetime
from crater_utils import CraterEvaluator, CraterVisualizer

def main():
    parser = argparse.ArgumentParser(description='Comprehensive YOLOv8 crater detection testing')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--dataset', type=str, default='crater_dataset_yolo',
                       help='Path to crater dataset')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.2,
                       help='IoU threshold for NMS')
    parser.add_argument('--max-det', type=int, default=1000,
                       help='Maximum detections per image')
    parser.add_argument('--visualize', action='store_true',
                       help='Create detailed visualizations')
    
    args = parser.parse_args()
    
    print("🌙 Lunar Crater Detection - Comprehensive Model Testing")
    print("=" * 60)
    
    # Verify inputs
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"❌ Dataset path not found: {dataset_path}")
        return
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"tests/test_results_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n🔬 Testing model: {model_path}")
    print(f"📊 Dataset: {dataset_path}")
    print(f"⚙️  Settings: conf={args.conf}, iou={args.iou}, max_det={args.max_det}")
    
    # Load model
    print(f"\n📦 Loading model...")
    model = YOLO(str(model_path))
    
    # Step 1: Get YOLOv8 standard metrics (mAP, precision, recall)
    print(f"\n📊 Running YOLOv8 validation on test dataset...")
    start_time = time.time()
    
    yaml_file = dataset_path / "dataset.yaml"
    
    # Run validation with output saved to test directory (not runs folder)
    yolo_results = model.val(
        data=str(yaml_file),
        split='test',
        conf=args.conf,  # Low threshold for mAP calculation
        iou=args.iou,
        max_det=args.max_det,
        verbose=False,
        save=False,  # Don't save extra files
        save_json=False,  # Don't save JSON
        plots=False,  # Don't create plots (we'll make our own)
        project=str(output_dir),  # Save to test output dir if needed
        name='yolo_validation'  # Subfolder name if save=True
    )
    
    yolo_time = time.time() - start_time
    
    # Extract YOLOv8 metrics
    yolo_metrics = {
        'precision': float(yolo_results.box.p[0]) if yolo_results.box.p[0] is not None else 0.0,
        'recall': float(yolo_results.box.r[0]) if yolo_results.box.r[0] is not None else 0.0,
        'map50': float(yolo_results.box.map50) if yolo_results.box.map50 is not None else 0.0,
        'map50_95': float(yolo_results.box.map) if yolo_results.box.map is not None else 0.0
    }
    
    # Calculate F1
    if yolo_metrics['precision'] + yolo_metrics['recall'] > 0:
        yolo_metrics['f1'] = float(2 * yolo_metrics['precision'] * yolo_metrics['recall'] / 
                                  (yolo_metrics['precision'] + yolo_metrics['recall']))
    else:
        yolo_metrics['f1'] = 0.0
    
    print(f"\n📈 YOLOv8 Testing Metrics:")
    print(f"   Precision: {yolo_metrics['precision']:.3f}")
    print(f"   Recall: {yolo_metrics['recall']:.3f}")
    print(f"   F1 Score: {yolo_metrics['f1']:.3f}")
    print(f"   mAP@50: {yolo_metrics['map50']:.3f}")
    print(f"   mAP@50-95: {yolo_metrics['map50_95']:.3f}")
    
    # Step 2: Get crater-specific metrics
    print(f"\n🌙 Evaluating crater-specific metrics...")
    evaluator = CraterEvaluator()
    
    crater_metrics = evaluator.evaluate_model_on_dataset(
        model,
        dataset_path,
        split='test',
        conf=args.conf,  # Use actual conf for crater metrics
        iou_nms=args.iou,
        max_det=args.max_det
    )
    
    crater_time = time.time() - start_time - yolo_time
    
    # Display crater metrics
    evaluator.print_crater_metrics(crater_metrics, "Crater-Specific Results")
    
    # Additional statistics
    print(f"\n📈 Testing Statistics:")
    print(f"   Total images tested: {crater_metrics['num_images']}")
    print(f"   Total detections: {crater_metrics['total_predictions']}")
    print(f"   Detections per image: {crater_metrics['total_predictions']/crater_metrics['num_images']:.1f}")
    print(f"   YOLOv8 eval time: {yolo_time:.1f}s")
    print(f"   Crater eval time: {crater_time:.1f}s")
    
    # Save all results
    results_data = {
        'model_path': str(model_path),
        'dataset_path': str(dataset_path),
        'test_settings': {
            'conf_threshold': args.conf,
            'iou_threshold': args.iou,
            'max_detections': args.max_det
        },
        'yolo_metrics': yolo_metrics,
        'crater_metrics': {k: v for k, v in crater_metrics.items()},
        'timestamp': timestamp,
        'evaluation_time_seconds': {
            'yolo_validation': yolo_time,
            'crater_evaluation': crater_time,
            'total': yolo_time + crater_time
        }
    }
    
    results_file = output_dir / "test_results.json"
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to: {results_file}")
    
    # Step 3: Create visualizations if requested
    if args.visualize:
        print("\n🖼️  Creating visualizations...")

        # Get test images
        test_images = list((dataset_path / "test" / "images").glob("*.png"))[:4]
    
        # Use enhanced CraterVisualizer
        CraterVisualizer.visualize_predictions(
            model,
            test_images,
            save_path=output_dir / "detection_visualizations.png",
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            show_ground_truth=True,
            label_dir=dataset_path / "test" / "labels",
            grid_shape=(2, 2),  # Force 2x2 grid
        )
        
        # Performance plots
        CraterVisualizer.create_performance_plots(
            yolo_metrics, 
            crater_metrics, 
            save_path=output_dir / "performance_plots.png"
        )
    
    print(f"\n✅ Testing complete! All outputs saved to: {output_dir}")

if __name__ == "__main__":
    main()
