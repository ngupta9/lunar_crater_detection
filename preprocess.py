#!/usr/bin/env python3
"""
Lunar Crater Detection - Data Preprocessing Script

This script downloads and prepares the lunar crater dataset for YOLOv8 training.
Converts from custom annotation format to YOLO format, creates proper splits, and
visualizes the dataset.

Usage:
    python preprocess.py --visualize
"""

import subprocess
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import argparse
from tqdm import tqdm
import yaml
from crater_utils import CraterVisualizer

def download_crater_dataset(output_dir="data"):
    """Download the lunar crater detection dataset from GitHub
    
    Args:
        output_dir: Path to downloaded LRO dataset

    Returns:
        Path to the LRO_DATA directory if successful, None otherwise
    """
    
    print("🚀 Downloading Lunar Crater Detection Dataset...")
    print("=" * 50)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    repo_url = "https://github.com/yizuifangxiuyh/Lunar_Crater_Detection_Data.git"
    
    # Check if dataset already exists and is valid
    if output_path.exists():
        lro_data_path = output_path / "LRO_DATA"
        if lro_data_path.exists() and list(lro_data_path.glob("**/*.png")):
            print(f"✅ Dataset already exists at {lro_data_path}")
            return lro_data_path
    
    # Clone repository
    try:
        print(f"📡 Cloning repository to {output_path}")
        result = subprocess.run([
            "git", "clone", repo_url, str(output_path)
        ], capture_output=True, text=True, check=True)
        
        print("✅ Dataset downloaded successfully!")
        return lro_data_path
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error downloading dataset: {e}")
        print("Please ensure git is installed and internet connection is available")
        return None
    except FileNotFoundError:
        print("❌ Git not found. Please install git first")
        return None

def explore_dataset_structure(lro_data_path):
    """Explore and understand the dataset structure

    Args:
        lro_data_path: Path to the LRO_DATA directory

    Returns:
        splits_info: Dictionary containing information about the dataset splits
    """

    print(f"\n📁 Exploring Dataset Structure")
    print("=" * 50)
    
    if not lro_data_path.exists():
        print("❌ LRO_DATA directory not found")
        return False
    
    # Check splits
    splits_info = {}
    for split in ["train", "test"]:
        split_path = lro_data_path / split
        if split_path.exists():
            images = list(split_path.glob("*.png"))
            annotations = list(split_path.glob("*.txt"))
            splits_info[split] = {
                'images': len(images),
                'annotations': len(annotations),
                'path': split_path
            }
            print(f"✅ {split}: {len(images)} images, {len(annotations)} annotations")
        else:
            print(f"❌ {split} directory not found")
            return False
    
    return splits_info

def analyze_annotation_format(splits_info):
    """Analyze the annotation format to understand the data structure

    Args:
        splits_info: Information about the dataset splits

    Returns:
        List of columns in the annotation files, or None if error occurs
    """

    print(f"\n🔍 Analyzing Annotation Format")
    print("=" * 50)
    
    # Get a sample annotation file
    train_path = splits_info['train']['path']
    annotation_files = list(train_path.glob("*.txt"))
    
    if not annotation_files:
        print("❌ No annotation files found")
        return None
    
    sample_file = annotation_files[0]
    print(f"📄 Examining: {sample_file.name}")
    
    try:
        # Try reading as CSV first
        if ',' in open(sample_file, 'r').readline():
            df = pd.read_csv(sample_file)
            delimiter = "CSV"
        else:
            # Try space/tab delimited
            df = pd.read_csv(sample_file, sep='\s+')
            delimiter = "Space-delimited"
        
        print(f"✅ Format: {delimiter}")
        print(f"📊 Columns: {list(df.columns)}")
        print(f"📊 Shape: {df.shape}")
        print(f"📊 Sample rows:")
        print(df.head(3))
        
        # Analyze crater sizes and coordinates
        if 'W' in df.columns and 'H' in df.columns:
            print(f"\n📏 Crater size analysis:")
            print(f"Width - Min: {df['W'].min()}, Max: {df['W'].max()}, Mean: {df['W'].mean():.1f}")
            print(f"Height - Min: {df['H'].min()}, Max: {df['H'].max()}, Mean: {df['H'].mean():.1f}")
            
            unique_sizes = df[['W', 'H']].drop_duplicates()
            print(f"Unique sizes: {len(unique_sizes)}")
        
        return df.columns.tolist()
        
    except Exception as e:
        print(f"❌ Error reading annotation file: {e}")
        return None

def convert_to_yolo_format(lro_data_path, output_dir="crater_dataset_yolo"):
    """Convert custom crater annotations to YOLO format

    Args:
        lro_data_path: Path to the LRO_DATA directory
        output_dir: Directory to save the converted YOLO format dataset

    Returns:
        output_path: Path to the output directory
        conversion_stats: Dictionary containing conversion statistics
    """

    print(f"\n🔄 Converting to YOLO Format")
    print("=" * 50)
    
    # Setup paths
    output_path = Path(output_dir)
    
    # Create output directory structure
    output_path.mkdir(exist_ok=True)
    for split in ["train", "test"]:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)
    
    total_craters = 0
    conversion_stats = {}
    
    for split in ["train", "test"]:
        print(f"\n📁 Processing {split} split...")
        
        split_path = lro_data_path / split
        image_files = list(split_path.glob("*.png"))
        
        split_craters = 0
        processed_images = 0
        
        for img_file in tqdm(image_files, desc=f"Converting {split}"):
            # Find corresponding annotation file
            ann_file = img_file.with_suffix('.txt')
            
            if not ann_file.exists():
                print(f"⚠️  No annotation for {img_file.name}")
                continue
            
            # Get actual image dimensions
            try:
                with Image.open(img_file) as img:
                    img_width, img_height = img.size
            except Exception as e:
                print(f"❌ Error reading image {img_file.name}: {e}")
                continue

            # Copy image to output directory
            output_img = output_path / split / "images" / img_file.name
            shutil.copy2(img_file, output_img)
            
            # Convert annotations
            yolo_annotations = convert_single_annotation(ann_file, img_size=(img_width, img_height))
            
            if yolo_annotations:
                # Save YOLO format annotations
                output_ann = output_path / split / "labels" / f"{img_file.stem}.txt"
                with open(output_ann, 'w') as f:
                    for ann in yolo_annotations:
                        f.write(f"{ann}\n")
                
                split_craters += len(yolo_annotations)
                processed_images += 1
        
        conversion_stats[split] = {
            'images': processed_images,
            'craters': split_craters
        }
        
        total_craters += split_craters
        print(f"✅ {split}: {processed_images} images, {split_craters} craters")
    
    print(f"\n🎯 Conversion Summary:")
    print(f"Total images: {conversion_stats['train']['images'] + conversion_stats['test']['images']}")
    print(f"Total craters: {total_craters}")
    
    return output_path, conversion_stats

def convert_single_annotation(ann_file, img_size):
    """Convert a single annotation file to YOLO format

    Args:
        ann_file: Path to the annotation file
        img_size: Tuple containing the image width and height

    Returns:
        yolo_annotations: List of YOLO format annotations
    """

    img_width, img_height = img_size
    yolo_annotations = []
    
    try:
        # Read annotation file
        if ',' in open(ann_file, 'r').readline():
            df = pd.read_csv(ann_file)
        else:
            df = pd.read_csv(ann_file, sep='\s+')
        
        # Based on usage_example.py analysis:
        # X,Y = top-left corner coordinates  
        # W,H = width and height
        # C_X,CY = center coordinates (pre-calculated, but we calculate ourselves for accuracy)
        
        if 'X' not in df.columns or 'Y' not in df.columns or 'W' not in df.columns or 'H' not in df.columns:
            print(f"⚠️  Missing required columns (X,Y,W,H) in {ann_file}")
            return []
        
        # Extract coordinates - ALWAYS use X,Y as top-left and calculate center
        x_topleft = df['X'].values
        y_topleft = df['Y'].values  
        width = df['W'].values
        height = df['H'].values
        
        # Convert to center coordinates (YOLO format needs center)
        x_center = x_topleft + width / 2
        y_center = y_topleft + height / 2
        
        # Convert to YOLO format (normalized 0-1)
        for i in range(len(x_center)):
            # Normalize coordinates
            x_norm = x_center[i] / img_width
            y_norm = y_center[i] / img_height
            w_norm = width[i] / img_width
            h_norm = height[i] / img_height
            
            # Ensure coordinates are within bounds
            x_norm = max(0, min(1, x_norm))
            y_norm = max(0, min(1, y_norm))
            w_norm = max(0, min(1, w_norm))
            h_norm = max(0, min(1, h_norm))
            
            # YOLO format: class x_center y_center width height
            yolo_line = f"0 {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}"
            yolo_annotations.append(yolo_line)
    
    except Exception as e:
        print(f"❌ Error processing {ann_file}: {e}")
        return []
    
    return yolo_annotations

def create_validation_split(dataset_path, val_ratio=0.2, random_seed=42):
    """Create validation split from training data

    Args:
        dataset_path: Path to the dataset directory
        val_ratio: Proportion of the dataset to use for validation
        random_seed: Random seed for reproducibility

    Returns:
        True if the validation split was created successfully, False otherwise
    """

    print(f"\n📊 Creating Validation Split (ratio: {val_ratio})")
    print("=" * 50)
    
    dataset_path = Path(dataset_path)
    train_images = list((dataset_path / "train" / "images").glob("*.png"))
    
    if len(train_images) == 0:
        print("❌ No training images found")
        return False
    
    # Create validation directories
    (dataset_path / "val" / "images").mkdir(parents=True, exist_ok=True)
    (dataset_path / "val" / "labels").mkdir(parents=True, exist_ok=True)
    
    # Randomly select validation images
    np.random.seed(random_seed)
    val_count = int(len(train_images) * val_ratio)
    val_indices = np.random.choice(len(train_images), size=val_count, replace=False)
    
    print(f"📝 Moving {val_count} images from train to validation...")
    
    moved_images = 0
    for idx in val_indices:
        img_file = train_images[idx]
        label_file = dataset_path / "train" / "labels" / f"{img_file.stem}.txt"
        
        # Move image
        val_img_path = dataset_path / "val" / "images" / img_file.name
        shutil.move(img_file, val_img_path)
        
        # Move label if it exists
        if label_file.exists():
            val_label_path = dataset_path / "val" / "labels" / f"{img_file.stem}.txt"
            shutil.move(label_file, val_label_path)
        
        moved_images += 1
    
    print(f"✅ Moved {moved_images} images to validation")
    
    # Report final split
    final_train = len(list((dataset_path / "train" / "images").glob("*.png")))
    final_val = len(list((dataset_path / "val" / "images").glob("*.png")))
    print(f"📊 Final split: {final_train} train, {final_val} validation")
    
    return True

def create_dataset_yaml(dataset_path):
    """Create dataset.yaml configuration file for YOLOv8

    Args:
        dataset_path: Path to the dataset directory
    Returns:
        yaml_file: Path to the created dataset.yaml file
    """

    print(f"\n📄 Creating dataset.yaml")
    print("=" * 50)
    
    dataset_path = Path(dataset_path).absolute()
    
    # Count images in each split
    train_count = len(list((dataset_path / "train" / "images").glob("*.png")))
    val_count = len(list((dataset_path / "val" / "images").glob("*.png")))
    test_count = len(list((dataset_path / "test" / "images").glob("*.png")))
    
    yaml_content = {
        'path': str(dataset_path),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['crater'],
        'train_images': train_count,
        'val_images': val_count,
        'test_images': test_count,
        'description': 'LRO NAC Lunar Crater Detection Dataset',
        'source': 'https://github.com/yizuifangxiuyh/Lunar_Crater_Detection_Data',
        'resolution': '0.5 meters per pixel'
    }
    
    yaml_file = dataset_path / "dataset.yaml"
    with open(yaml_file, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    
    print(f"✅ Created: {yaml_file}")
    print(f"📊 Dataset summary:")
    print(f"   Classes: 1 (crater)")
    print(f"   Train: {train_count} images")
    print(f"   Val: {val_count} images")
    print(f"   Test: {test_count} images")
    
    return yaml_file

def visualize_samples(dataset_path, num_samples=4, split='train'):
    """Visualize sample images with annotations

    Args:
        dataset_path: Path to the dataset directory
        num_samples: Number of samples to visualize
        split: Dataset split (train/val/test)
    Returns:
        None
    """

    # Initialize dataset path
    dataset_path = Path(dataset_path)
    img_dir = dataset_path / split / "images"
    label_dir = dataset_path / split / "labels"

    # Get sample images
    images = list(img_dir.glob("*.png"))[:num_samples]
    
    if not images:
        print(f"❌ No images found in {img_dir}")
        return
    
    # Use the unified visualizer
    CraterVisualizer.visualize_predictions(
        model=None,  # No model, just show GT
        image_paths=images,
        show_ground_truth=True,
        label_dir=label_dir
    )
    
    plt.suptitle(f"Sample {split.title()} Images with Crater Annotations", fontsize=14)
    plt.show()
    print(f"✅ Displayed {len(images)} sample images")

def main():
    """Main preprocessing pipeline"""
    
    parser = argparse.ArgumentParser(description='Preprocess lunar crater dataset for YOLOv8')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                       help='Validation split ratio (default: 0.2)')
    parser.add_argument('--visualize', action='store_true',
                       help='Show sample visualizations')

    args = parser.parse_args()
    
    print("🌙 Lunar Crater Detection - Data Preprocessing")
    print("=" * 60)
    
    # Step 1: Download dataset
    lro_data_path = download_crater_dataset()
    if not lro_data_path:
        print("❌ Failed to download dataset")
        return
        
    # Step 2: Explore dataset structure
    splits_info = explore_dataset_structure(lro_data_path)
    if not splits_info:
        print("❌ Failed to explore dataset structure")
        return
    
    # Step 3: Analyze annotation format
    columns = analyze_annotation_format(splits_info)
    if not columns:
        print("❌ Failed to analyze annotation format")
        return
    
    # Step 4: Convert to YOLO format
    dataset_path, conversion_stats = convert_to_yolo_format(lro_data_path)
    
    # Step 5: Create validation split
    if not create_validation_split(dataset_path, args.val_ratio):
        print("❌ Failed to create validation split")
        return
    
    # Step 6: Create dataset.yaml
    create_dataset_yaml(dataset_path)

    # Step 7: Visualize samples (optional)
    if args.visualize:
        visualize_samples(dataset_path, split='train')
    
    print(f"\n🎉 Preprocessing Complete!")
    print("=" * 60)
    print(f"✅ Dataset ready at: {dataset_path}")

if __name__ == "__main__":
    main()
