#!/usr/bin/env python3
"""
Lunar Crater Detection - YOLOv8 Training Script

This script trains and evaluates a YOLOv8 model for lunar crater detection. 
Crater-specific metrics and visualizations are included to assess model performance.

Usage:
    python train.py --epochs 300 --batch 2 --visualize
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import time
import json
from datetime import datetime
import pandas as pd
from crater_utils import CraterEvaluator, CraterVisualizer

# ========================= TRAINING CONFIGURATION =========================

def get_crater_config(model_size='n', args=None):
    """Get crater-specific training configuration

    Args:
        model_size (str): The size of the model (n, s, m, l).
        args (argparse.Namespace, optional): Command line arguments.

    Returns:
        dict: The training configuration dictionary.
    """

    config = {
        # RTX 3070 Memory optimization
        'amp': True,
        'device': 0,
        'workers': 2,
        'cache': False,
        
        # Optimizer settings
        'optimizer': 'Adam',
        'lr0': 0.001,
        'cos_lr': True,
        
        # Crater-specific detection parameters
        'iou': 0.2,  # Lower IoU for overlapping craters
        'max_det': args.max_det if args else 1000,  # Maximum detections per image

        # Crater-specific augmentation
        'degrees': 90,
        'translate': 0.2,
        'scale': 0.5,
        'shear': 0,
        'perspective': 0,
        'flipud': 0.5,
        'fliplr': 0.5,
        
        # Illumination variations
        'hsv_h': 0.02,
        'hsv_s': 0.6,
        'hsv_v': 0.3,
        
        # Training strategy - more augmentation for small datasets
        'mosaic': 1.0,
        'mixup': 0.2,
        'copy_paste': 0.3,
        
        # Training schedule
        'patience': 100,
        'val': True,
        'plots': True,
        'multi_scale': True,
        'close_mosaic': 10,
        'verbose': False,
    }
    
    # Only add batch and imgsz if explicitly provided
    if args and hasattr(args, 'batch') and args.batch:
        config['batch'] = args.batch
    if args and hasattr(args, 'imgsz') and args.imgsz:
        config['imgsz'] = args.imgsz
    
    return config

# ========================= MAIN TRAINING FUNCTION =========================

def main():
    parser = argparse.ArgumentParser(description='Lunar crater detection training')
    parser.add_argument('--dataset', type=str, default='crater_dataset_yolo',
                       help='Path to crater dataset in YOLO format')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=2,
                       help='Override batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Override image size')
    parser.add_argument('--model-size', type=str, default='n', 
                       choices=['n', 's', 'm', 'l'],
                       help='YOLOv8 model size')
    parser.add_argument('--visualize', action='store_true',
                       help='Create sample visualizations after training')
    parser.add_argument('--max-det', type=int, default=1000,
                       help='Maximum number of detections per image')

    args = parser.parse_args()
    
    print("🌙 Lunar Crater Detection - YOLOv8 Training")
    print("=" * 60)
    
    # Step 1: Verify dataset exists
    dataset_path = Path(args.dataset)
    yaml_file = dataset_path / "dataset.yaml"
    
    if not yaml_file.exists():
        print(f"❌ Dataset YAML not found: {yaml_file}")
        print(f"   Please run preprocessing first:")
        print(f"   python preprocess.py")
        return
    
    print(f"✅ Using dataset: {dataset_path}")
    
    # Step 2: Get configuration
    config = get_crater_config(args.model_size, args)
    
    print(f"\n📋 Configuration:")
    print(f"   Model: YOLOv8{args.model_size}")
    print(f"   Batch size: {config['batch']}")
    print(f"   Image size: {config['imgsz']}")
    print(f"   Learning rate: {config['lr0']}")
    print(f"   Patience: {config['patience']}")
    
    # Step 3: Initialize model
    model_name = f'yolov8{args.model_size}.pt'
    print(f"\n🚀 Initializing {model_name}...")
    model = YOLO(model_name)
    
    # Step 4: Start training
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"crater_detect_{timestamp}"
    
    print(f"\n🏋️  Starting training...")
    start_time = time.time()
    
    try:
        results = model.train(
            data=str(yaml_file),
            epochs=args.epochs,
            project="runs",
            name=run_name,
            **config
        )
        
        training_time = time.time() - start_time
        print(f"\n🎉 Training completed in {training_time/60:.1f} minutes!")
        
        # Get run directory
        if hasattr(results, 'save_dir'):
            run_dir = Path(results.save_dir)
        else:
            run_dir = Path("runs") / run_name
        
        # Step 5: Evaluate with crater-specific metrics
        best_model_path = run_dir / "weights" / "best.pt"
        if best_model_path.exists():
            # Load model once
            model = YOLO(str(best_model_path))
            
            # Use CraterEvaluator for crater-specific metrics only
            print(f"\n🌙 Evaluating crater-specific metrics...")
            evaluator = CraterEvaluator()
            
            crater_metrics = evaluator.evaluate_model_on_dataset(
                model,  # Pass the loaded model
                dataset_path,
                split='val',
                iou_nms=config.get('iou', 0.2),
                max_det=config.get('max_det', 1000)
            )
            
            evaluator.print_crater_metrics(crater_metrics)
            
            # Save crater metrics
            with open(run_dir / "crater_metrics.json", 'w') as f:
                json.dump(crater_metrics, f, indent=2)
        
        # Step 6: Visualize results
        if args.visualize:
            print(f"\n🖼️  Creating visualizations...")

            # Get validation images
            val_images = list((dataset_path / "val" / "images").glob("*.png"))[:2]
            print(val_images)
    
            CraterVisualizer.visualize_predictions(
                model,  # Use the loaded model object
                val_images,
                save_path=run_dir / "detection_results.png",
                conf=0.25,
                iou=0.2,
                max_det=config.get('max_det', 1000),
                show_ground_truth=True,  # Add this to show GT
                label_dir=dataset_path / "val" / "labels",  # Add this
                grid_shape=(1,2),
                use_circles_for_gt=True  # Use nice circles
            )
        
        # Step 7: Extract best metrics from training
        try:
            results_csv = run_dir / "results.csv"
            if results_csv.exists():
                df = pd.read_csv(results_csv)
                df.columns = df.columns.str.strip()
                
                best_map50 = df['metrics/mAP50(B)'].max()
                best_epoch = df['metrics/mAP50(B)'].idxmax()
                
                print(f"\n📈 Training Metrics:")
                print(f"   Best mAP50: {best_map50:.3f} (epoch {best_epoch})")
                
        except Exception as e:
            print(f"⚠️  Could not extract training metrics: {e}")
        
        print(f"\n📁 Results saved to: {run_dir}")
        
        # Final summary
        print(f"\n📋 Training Summary:")
        print(f"   Dataset: {dataset_path.name}")
        print(f"   Model: YOLOv8{args.model_size}")
        print(f"   Epochs: {args.epochs}")
        print(f"   Training time: {training_time/60:.1f} minutes")
        print(f"   Best model: {best_model_path}")
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    main()