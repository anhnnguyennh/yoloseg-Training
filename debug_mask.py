import cv2
import json
import numpy as np

seg = cv2.imread('dataset/Run1/semantic_segmentation_0000.png', cv2.IMREAD_UNCHANGED)
print(f"Shape: {seg.shape}")
print(f"Dtype: {seg.dtype}")
print(f"Unique colors (first 10): {np.unique(seg.reshape(-1, seg.shape[2]), axis=0)[:10]}")

with open('dataset/Run1/semantic_segmentation_labels_0000.json') as f:
    labels = json.load(f)
    
tactile_color = None
for color_str, info in labels.items():
    if 'tactile_paving' in info['class']:
        tactile_color = eval(color_str)
        print(f"\nTactile paving color from JSON: {tactile_color}")
        break

if tactile_color:
    mask = np.all(seg == tactile_color, axis=2)
    print(f"Pixels matching tactile_paving: {mask.sum()}")
