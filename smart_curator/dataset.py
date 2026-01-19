import torch
import cv2
import numpy as np
import os
import lightly
from lightly.data import LightlyDataset
from torch.utils.data import Dataset
from torchvision import transforms

class VideoDataset(Dataset):
    """
    Wraps lightly.data.LightlyDataset to provide frame streaming with artifact filtering
    and sharpness metrics calculation.
    """
    def __init__(self, video_path, resize_to=518):
        self.video_path = video_path
        self.resize_to = resize_to
        
        # Configure LightlyDataset for single video file
        input_dir = os.path.dirname(os.path.abspath(video_path))
        filename = os.path.basename(video_path)
        
        self.dataset = LightlyDataset(
            input_dir=input_dir,
            filenames=[filename],
            num_workers_video_frame_counting=0
        )
        
        self.total_frames = len(self.dataset)
        print(f"Dataset loaded: {self.total_frames} frames.")

        # Standard Transform for SimCLR/DINOv2 (ImageNet Normalization)
        # using resize_to (518 for DINOv2-L)
        self.transform = transforms.Compose([
            transforms.Resize((self.resize_to, self.resize_to)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return self.total_frames

    def __getitem__(self, idx):
        pil_image, _, _ = self.dataset[idx]
        frame_tensor = self.transform(pil_image)
        
        frame_np = np.array(pil_image)
        frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        
        is_valid = self._validate_frame(frame_bgr)

        # Calculate Sharpness using Laplacian Variance on resized proxy (1024px width)
        h, w = frame_bgr.shape[:2]
        scale = 1024 / w
        if scale < 1.0:
            work_img = cv2.resize(frame_bgr, (1024, int(h * scale)))
        else:
            work_img = frame_bgr
        
        gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)
        
        timestamp = idx / 24.0

        return frame_tensor, idx, timestamp, sharpness, brightness, is_valid

    def _validate_frame(self, frame_bgr) -> bool:
        """
        Validates frame based on content. Rejects black frames, 
        error screens (Media Offline), and low-entropy images.
        """
        # 1. Reject very dark frames
        if np.mean(frame_bgr) < 5.0: 
            return False

        # 2. Reject "Digital Black" (Artificial error screens w/ logos)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        black_pixels = np.sum(gray < 10)
        total_pixels = gray.size
        
        if (black_pixels / total_pixels) > 0.50:
            return False

        # 3. Reject "Media Offline" Red Screens
        # Check for dominant Red channel
        mean_b, mean_g, mean_r = cv2.mean(frame_bgr)[:3]
        if mean_r > 100 and mean_g < 50 and mean_b < 50:
             return False
            
        # 4. Reject Low Entropy (Solid colors / Text)
        thumb = cv2.resize(frame_bgr, (128, 128))
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]
        _, enc = cv2.imencode('.jpg', thumb, encode_param)
        
        # Threshold: < 1600 bytes usually indicates simple artificial content
        if len(enc) < 1600:
            return False
            
        return True

    def get_generator(self):
        """
        Returns a generator that prefetches frames using parallel workers.
        Optimized for high-throughput (8 workers).
        """
        loader = torch.utils.data.DataLoader(
            self, 
            batch_size=1, 
            shuffle=False, 
            num_workers=8, 
            prefetch_factor=2,
            pin_memory=True
        )
        
        for frame_batch, idx_batch, ts_batch, sharp_batch, bright_batch, valid_batch in loader:
            # Unpack single item from batch of size 1
            frame_tensor = frame_batch[0]
            idx = int(idx_batch[0])
            timestamp = float(ts_batch[0])
            sharpness = float(sharp_batch[0])
            brightness = float(bright_batch[0])
            is_valid = bool(valid_batch[0])
            
            yield frame_tensor, idx, timestamp, sharpness, brightness, is_valid
