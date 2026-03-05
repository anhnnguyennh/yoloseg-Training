import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import shutil

# CONFIGURE YOUR CLASSES HERE
SELECTED_CLASSES = ['tactile_paving']  # Edit this list

dataset_root = Path('dataset')
output_root = Path('yolo_dataset')

def parse_class_name(class_str):
    """Extract primary class from comma-separated class string"""
    return class_str.split(',')[0]

def get_all_classes():
    """Scan all label files to find unique classes"""
    all_classes = set()
    for run_dir in sorted(dataset_root.glob('Run*')):
        for label_file in run_dir.glob('semantic_segmentation_labels_*.json'):
            with open(label_file) as f:
                data = json.load(f)
                for color_key, info in data.items():
                    class_name = parse_class_name(info['class'])
                    if class_name not in ['BACKGROUND', 'UNLABELLED']:
                        all_classes.add(class_name)
    return sorted(all_classes)

def create_yolo_labels(seg_mask, label_data, class_to_idx, img_h, img_w):
    """Convert semantic segmentation to YOLO instance segmentation format"""
    labels = []
    
    for color_str, info in label_data.items():
        class_name = parse_class_name(info['class'])
        if class_name not in class_to_idx:
            continue
        
        color_rgba = eval(color_str)
        # OpenCV loads as BGRA, JSON has RGBA - convert
        color_bgra = (color_rgba[2], color_rgba[1], color_rgba[0], color_rgba[3])
        
        mask = np.all(seg_mask == color_bgra, axis=2).astype(np.uint8)
        
        if mask.sum() == 0:
            continue
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if len(contour) < 3:
                continue
            
            contour = contour.squeeze()
            if contour.ndim == 1:
                continue
            
            norm_coords = []
            for x, y in contour:
                norm_coords.extend([x / img_w, y / img_h])
            
            labels.append(f"{class_to_idx[class_name]} {' '.join(map(str, norm_coords))}")
    
    return labels

def main():
    # Get all available classes
    all_classes = get_all_classes()
    print(f"Available classes: {all_classes}")
    
    # Filter selected classes
    selected = [c for c in SELECTED_CLASSES if c in all_classes]
    class_to_idx = {c: i for i, c in enumerate(selected)}
    
    print(f"\nTraining with classes: {selected}")
    
    # Create output structure
    for split in ['train', 'val']:
        (output_root / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_root / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Process all runs
    runs = sorted(dataset_root.glob('Run*'))
    split_idx = int(len(runs) * 0.8)
    
    for idx, run_dir in enumerate(runs):
        split = 'train' if idx < split_idx else 'val'
        
        for i in range(10):
            img_file = run_dir / f'rgb_{i:04d}.png'
            seg_file = run_dir / f'semantic_segmentation_{i:04d}.png'
            label_file = run_dir / f'semantic_segmentation_labels_{i:04d}.json'
            
            if not all([img_file.exists(), seg_file.exists(), label_file.exists()]):
                continue
            
            # Copy image
            out_img = output_root / split / 'images' / f'{run_dir.name}_{i:04d}.png'
            shutil.copy(img_file, out_img)
            
            # Create YOLO label
            seg_mask = cv2.imread(str(seg_file), cv2.IMREAD_UNCHANGED)
            with open(label_file) as f:
                label_data = json.load(f)
            
            img_h, img_w = seg_mask.shape[:2]
            labels = create_yolo_labels(seg_mask, label_data, class_to_idx, img_h, img_w)
            
            out_label = output_root / split / 'labels' / f'{run_dir.name}_{i:04d}.txt'
            with open(out_label, 'w') as f:
                f.write('\n'.join(labels))
    
    # Create data.yaml
    yaml_content = f"""path: {output_root.absolute()}
train: train/images
val: val/images

nc: {len(selected)}
names: {selected}
"""
    
    with open(output_root / 'data.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"\nDataset created at: {output_root.absolute()}")
    print(f"Config file: {output_root / 'data.yaml'}")

if __name__ == '__main__':
    main()
