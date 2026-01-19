import torch
import torch.nn as nn
import torchvision
import numpy as np
from tqdm import tqdm
from typing import Tuple, List, Dict, Any

from lightly.models.modules import heads

class SimCLR(nn.Module):
    """
    SimCLR model wrapper using Lightly components.
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.projection_head = heads.SimCLRProjectionHead(
            input_dim=512, 
            hidden_dim=512,
            output_dim=128,
        )

    def forward(self, x):
        features = self.backbone(x).flatten(start_dim=1)
        z = self.projection_head(features)
        return features

class Embedder:
    def __init__(self, device='cuda', model_type='dinov2_vitl14'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading Model: {model_type}...")
        self.model = torch.hub.load('facebookresearch/dinov2', model_type)
        self.model.to(self.device)
        self.model.eval()
        
    def get_transform(self):
        # DINOv2 High-Res (518x518)
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize(518),
            transforms.CenterCrop(518),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def embed_video(self, dataset, batch_size=128) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Generates embeddings for the video using DINOv2.
        """
        embeddings = []
        metadata = []
        
        generator = dataset.get_generator()
        
        batch_tensors = []
        batch_meta = []
        
        print(f"Extracting embeddings (DINOv2 ViT-L @ 518px) [Batch: {batch_size}]...")
        # Smooth progress bar
        pbar = tqdm(total=dataset.total_frames, unit="frame", mininterval=0.1, smoothing=0.1)
        
        try:
            for frame_tensor, idx, timestamp, sharpness, brightness, is_valid in generator:
                pbar.update(1)
                
                meta = {
                    'frame_idx': idx,
                    'timestamp': float(timestamp),
                    'sharpness': float(sharpness),
                    'brightness': float(brightness),
                    'is_valid': bool(is_valid)
                }
                
                if is_valid:
                    batch_tensors.append(frame_tensor)
                    batch_meta.append(meta) 
                
                if len(batch_tensors) == batch_size:
                    self._process_batch(batch_tensors, embeddings)
                    metadata.extend(batch_meta)
                    batch_tensors = []
                    batch_meta = []
            
            # Process remaining
            if batch_tensors:
                self._process_batch(batch_tensors, embeddings)
                metadata.extend(batch_meta)
                
        except Exception as e:
            print(f"Error during embedding generation: {e}")
            raise e
        finally:
            pbar.close()
            
        return np.vstack(embeddings), metadata 

    def _process_batch(self, batch_tensors, embeddings_list):
        batch = torch.stack(batch_tensors).to(self.device)
        # Optimization: Use AMP (Automatic Mixed Precision)
        with torch.amp.autocast('cuda'):
            with torch.no_grad():
                emb = self.model(batch)
                # Normalize embeddings (L2)
                emb = torch.nn.functional.normalize(emb, dim=1)
                embeddings_list.append(emb.float().cpu().numpy()) # Cast back to float32 for numpy
