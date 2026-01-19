"""
Lightly-GS: Video Curation Pipeline

This script serves as the main entry point for the "Smart Curation" workflow.
It processes raw video files, extracting frames that are:
1. Semantically Diverse (using Lightly Coreset selection on DINOv2 embeddings)
2. Visually Sharp (using Laplacian Variance)
3. Free of Artifacts (filtering out "Digital Black" and "Media Offline" errors)

The output is a dataset ready for 3D Gaussian Splatting (Nerfstudio/Colmap).
"""

import argparse
import os
import time
import csv
import numpy as np
import sys

# Ensure local module is found
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smart_curator.dataset import VideoDataset
from smart_curator.embedder import Embedder
from smart_curator.selector import Selector
from smart_curator.extractor import Extractor

def main():
    parser = argparse.ArgumentParser(description="Smart Video Curation for 3D Gaussian Splatting")
    parser.add_argument("--input", type=str, required=True, help="Path to input video (ProRes .mov)")
    parser.add_argument("--output", type=str, required=True, help="Directory to save curated frames")
    parser.add_argument("--n_frames", type=int, default=600, help="Number of frames to select")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--visualize", action="store_true", help="Launch Lightly Studio after processing")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    start_time = time.time()
    
    # Dataset Initialization
    print(f"Initializing dataset for {args.input}...")
    dataset = VideoDataset(video_path=args.input)
    print(f"Total frames: {dataset.total_frames}")
    
    # Embedding Generation
    print("Initializing Embedder...")
    embedder = Embedder(device=args.device)
    embeddings, valid_metadata = embedder.embed_video(dataset)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Valid frames processed: {len(valid_metadata)} / {dataset.total_frames}")
    
    if len(valid_metadata) < args.n_frames:
        print(f"Warning: Requested {args.n_frames} frames but only {len(valid_metadata)} are valid. Selecting all valid.")
        args.n_frames = len(valid_metadata)
    
    selector = Selector(n_selection=args.n_frames)
    selected_metadata, _ = selector.select(embeddings, valid_metadata)
    
    extractor = Extractor(output_dir=args.output)
    extractor.extract(args.input, selected_metadata)
    
    csv_path = os.path.join(args.output, "metadata.csv")
    fieldnames = ['frame_idx', 'timestamp', 'sharpness', 'brightness', 'anomaly_score', 'selected', 'filename']
    
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for meta in valid_metadata:
            meta['filename'] = f"frame_{meta['frame_idx']:05d}.png"
            row = {k: meta.get(k) for k in fieldnames}
            writer.writerow(row)
    
    print(f"Done in {time.time() - start_time:.2f}s")
    print(f"Output: {args.output}")

    # Visualization
    if args.visualize:
        try:
            from view_results import visualize_folder
            video_name = os.path.splitext(os.path.basename(args.input))[0]
            visualize_folder(args.output, video_name)
        except ImportError:
            print("Warning: Could not import view_results.py.")

if __name__ == "__main__":
    main()
