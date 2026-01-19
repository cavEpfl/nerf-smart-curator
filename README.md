# Smart NeRF Curator: DINOv2 Powered Frame Selection

Optimizing 3D Gaussian Splats (or NeRFs) on video footage is inefficient. It leads to:
- **Slow Training**: Processing thousands of redundant frames.
- **Artifacts**: Blurry frames ruin the reconstruction.
- **VRAM Bloat**: Massive point clouds from redundant views.

This repo uses **DINOv2** to intelligently curate video scans *before* they hit the training pipeline.

---

## The Workflow

1.  **Input**: High Quality Video (ProRes/Mov).
2.  **Filter**: Automatically drops artifact-heavy frames (Digital Black, Media Offline).
3.  **Curate**: Uses **K-Means Clustering** (on DINOv2 embeddings) to pick diverse, sharp frames.
4.  **Train**: Exports to **Colmap** & **Nerfstudio**.

## Tech Stack

-   **Lightly SSL**: High-quality embeddings from Self-Supervised Learning.

-   **DINOv2 (Meta)**: Vision Transformer (ViT-L/14) for fine-grained semantics.
-   **Colmap**: Structure-from-Motion (SfM).
-   **Nerfstudio**: State-of-the-art 3D training.
    -   **Splatfacto-Deform**: A modified implementation for deforming splats (not accessible in standard Nerfstudio).

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/nerf-smart-curator.git
cd nerf-smart-curator

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Curate
Extract the best frames. This runs DINOv2 clustering and sharpness checks.
```bash
python curate_video.py --input ./video.mov --output ./dataset_v1
```

### 2. Visualize & Refine
Launch the local tagger to verify selection.
```bash
python view_results.py --input ./dataset_v1
# Open http://localhost:8001
```

### 3. Export
Generate a clean folder directly for Colmap.
```bash
python export_tag.py --input ./dataset_v1 --output ./colmap_ready
```

### 4. Train (Neuralsplat / Nerfstudio)
Run the professional reconstruction pipeline.

```bash
# 1. Feature Extraction & Matching
mkdir -p ./colmap_workspace
colmap feature_extractor \
   --database_path ./colmap_workspace/database.db \
   --image_path ./colmap_ready \
   --ImageReader.single_camera 1

# Option A: Exhaustive Matching (Best Quality)
colmap exhaustive_matcher \
   --database_path ./colmap_workspace/database.db

# Option B: Sequential Matching (Faster)
# colmap sequential_matcher \
#    --database_path ./colmap_workspace/database.db \
#    --SequentialMatching.overlap 20

# 2. Sparse Reconstruction
mkdir -p ./colmap_workspace/sparse
colmap mapper \
    --database_path ./colmap_workspace/database.db \
    --image_path ./colmap_ready \
    --output_path ./colmap_workspace/sparse

# 3. Setup Nerfstudio Structure
mkdir -p colmap_workspace/images
cp -r ./colmap_ready/* ./colmap_workspace/images/

# 4. Train Splatfacto (Optimized for RTX 3090 / 24GB VRAM)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ns-train splatfacto-deform \
    --vis tensorboard \
    --data ./colmap_workspace \
    colmap \
    --downscale-factor 2 \
    --eval-mode all
```

### 5. View
Visualize the results.
> [!NOTE]
> The config path is printed at the end of the training process. Update the timestamp below to match your specific run.

```bash
ns-viewer --load-config outputs/colmap_workspace/splatfacto-deform/{TIMESTAMP}/config.yml
```

---

## Deep Dive: How it Works

### 1. Filtration (Artifact Removal)
We verify frame integrity using fast heuristics:
*   **Digital Black**: Rejects artificial mattes (>50% pixels < 10 intensity).
*   **Media Offline**: Detects "Red Screen" error handlers.
*   **Low Entropy**: Checks JPEG compression size to filter solid colors/text plates.

### 2. Sharpness Calculation
We compute the **Variance of the Laplacian** (`cv2.Laplacian(img).var()`) on a 1024px proxy. This standard metric effectively isolates motion blur.

### 3. Diversity Selection (DINOv2)
We extract CLS tokens from **DINOv2 (ViT-L/14)** and run **K-Means Clustering**.
*   **Why DINOv2?**: Unlike ResNet, DINOv2 captures fine-grained semantic details (micro-expressions, texture changes) crucial for 3D reconstruction.
*   **Process**: We cluster frames into `N` groups and pick the **single sharpest frame** from each, ensuring maximum coverage with minimum redundancy.
*   **Sequence**: Selected frames are re-sorted by time to preserve compatibility with Colmap's Sequential Matcher.

---

## Citations

*   **Nerfstudio**: [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio)
*   **Lightly SSL**: [lightly-ai/lightly](https://github.com/lightly-ai/lightly)
*   **Lightly Studio**: [lightly-ai/lightly-studio](https://github.com/lightly-ai/lightly-studio)
*   **DINOv2**: [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
*   **Colmap**: [colmap/colmap](https://github.com/colmap/colmap)
