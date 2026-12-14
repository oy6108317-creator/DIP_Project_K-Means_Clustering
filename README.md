# Image Segmentation using K-Means Clustering

This project implements image segmentation using the K-Means clustering algorithm in Python. It includes a Jupyter Notebook to test and compare different `K` values step by step, along with a Tkinter GUI to run segmentation interactively on any image.

## Libraries Used

- Python 3.x
- `opencv-python`
- `scikit-learn`
- `numpy`
- `matplotlib`
- `Pillow`
- `tkinter` (built-in with Python)

## Code & How It Works

### 1. Image Loading & Denoising
Loads the input image and applies a 5x5 Gaussian blur filter to reduce noise before clustering.

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

img = cv2.imread("image.jpg")
denoised_img = cv2.GaussianBlur(img, (5, 5), 0)
```

### 2. Image Type Detection & Contrast Enhancement
Automatically checks if the image is grayscale or RGB. For grayscale images, histogram equalization is applied directly; for color images, it converts to the `LAB` color space and equalizes only the `L` (lightness) channel so contrast improves without distorting colors.

```python
b, g, r = cv2.split(denoised_img)
is_grayscale = np.array_equal(b, g) and np.array_equal(g, r)

def apply_hist_eq(bgr_img, is_grayscale):
    if is_grayscale:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)
    else:
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        l_eq = cv2.equalizeHist(l)
        return cv2.cvtColor(cv2.merge((l_eq, a, b_ch)), cv2.COLOR_LAB2RGB)

equalized_img = apply_hist_eq(denoised_img, is_grayscale)
```

### 3. K-Means Clustering
Flattens the enhanced image into a 2D pixel array, runs K-Means for `K = 2, 3, 5, 8`, and reconstructs each segmented image by replacing every pixel with its cluster center color.

```python
channels = 1 if is_grayscale else 3
pixel_values = np.float32(equalized_img.reshape((-1, channels)))

k_values = [2, 3, 5, 8]
segmented_images = {}

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixel_values)
    centers = np.uint8(kmeans.cluster_centers_)
    segmented_images[k] = centers[labels].reshape(equalized_img.shape)
```

### 4. Visual Comparison Grid & GUI
Displays a 2x4 comparison grid showing the preprocessing stages in the top row and the segmented outputs for each `K` in the bottom row. The `gui.py` script wraps the same pipeline inside a Tkinter interface to upload images and test different `K` values interactively.

```python
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.ravel()

axes[0].imshow(original_rgb)
axes[0].set_title("1. Original Image", fontsize=11, fontweight='bold')
axes[0].axis('off')

axes[1].imshow(denoised_rgb)
axes[1].set_title("2. Denoised Only", fontsize=11, fontweight='bold')
axes[1].axis('off')

axes[2].imshow(equalized_only_img, cmap='gray' if is_grayscale else None)
axes[2].set_title("3. Hist Equalized Only", fontsize=11, fontweight='bold')
axes[2].axis('off')

axes[3].imshow(equalized_img, cmap='gray' if is_grayscale else None)
axes[3].set_title("4. Denoised + Hist Equalized", fontsize=11, fontweight='bold')
axes[3].axis('off')

for idx, k in enumerate(k_values, start=4):
    seg_img = segmented_images[k]
    axes[idx].imshow(seg_img, cmap='gray' if is_grayscale else None)
    axes[idx].set_title(f"Segmented (K = {k})", fontsize=11, fontweight='bold')
    axes[idx].axis('off')

plt.tight_layout()
plt.show()
```

## Project Files

```text
├── segmentation.ipynb   # Main notebook (preprocessing, K-Means, 2x4 comparison plot)
├── gui.py               # Tkinter desktop interface
├── sample_images/       # Sample RGB and grayscale images for testing
└── README.md
```

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/oy6108317-creator/DIP_Project_K-Means_Clustering.git](https://github.com/oy6108317-creator/DIP_Project_K-Means_Clustering.git)
   cd DIP_Project_K-Means_Clustering
   ```

2. **Install the required libraries:**
   ```bash
   pip install opencv-python scikit-learn numpy matplotlib Pillow
   ```

3. **Run the GUI:**
   ```bash
   python gui.py
   ```

4. **Or run the Jupyter Notebook:**
   ```bash
   jupyter notebook segmentation.ipynb
   ```
