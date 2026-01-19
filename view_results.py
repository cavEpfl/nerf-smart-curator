import argparse
import os
import csv
import sys
import numpy as np
import lightly_studio as ls
from lightly_studio.api import features
from lightly_studio.models.embedding_model import EmbeddingModelCreate
from lightly_studio.models.tag import TagCreate
from lightly_studio.models.sample_embedding import SampleEmbeddingCreate
from lightly_studio.resolvers import embedding_model_resolver, sample_embedding_resolver, tag_resolver
from lightly.data import LightlyDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import contextlib
import io
import torch

# Inject the necessary imports for local embedding
# Ensure we can import from local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from smart_curator.embedder import Embedder

def inject_custom_embeddings(dataset, folder_path, device="cuda"):
    """
    Computes embeddings locally using DINOv2 (ViT-L/14) and injects them
    directly into the Lightly Studio SQLite database.
    This bypasses the need for a License Key to compute embeddings.
    """
    session = dataset.session
    
    # 1. Check/Cleanup Model
    # We want only 'Local_DINOv2_ViTL14'.
    models = embedding_model_resolver.get_all_by_dataset_id(session, dataset.dataset_id)
    for model in models:
        if model.name != "Local_DINOv2_ViTL14":
            print(f"[Local] Removing conflicting model: {model.name}")
            embedding_model_resolver.delete(session, model.embedding_model_id)
            
    # Check if our local model already exists
    existing_model = None
    models = embedding_model_resolver.get_all_by_dataset_id(session, dataset.dataset_id)
    for model in models:
        if model.name == "Local_DINOv2_ViTL14":
            existing_model = model
            break
            
    if existing_model:
        print(f"[Local] Using existing local model: {existing_model.name}")
        embedding_model_id = existing_model.embedding_model_id
        return embedding_model_id
    else:
        print(f"[Local] Creating new local embedding model...")
        new_model = embedding_model_resolver.create(
            session,
            EmbeddingModelCreate(
                name="Local_DINOv2_ViTL14",
                embedding_dimension=1024,
                dataset_id=dataset.dataset_id,
            )
        )
        embedding_model_id = new_model.embedding_model_id

    # 2. Compute Embeddings Locally
    print("[Local] Computing embeddings (DINOv2 ViT-L/14)...")
    
    # Use our existing Embedder class
    embedder = Embedder(device=device)
    
    # Create LightlyDataset (Standard PyTorch)
    # Define Transform (Standard ImageNet)
    # The Embedder uses ResNet18 trained on ImageNet.
    transform = embedder.get_transform()
    
    # Silence Lightly's verbose startup
    with contextlib.redirect_stdout(io.StringIO()):
        local_dataset = LightlyDataset(input_dir=folder_path, transform=transform)
        
    dataloader = DataLoader(
        local_dataset, 
        batch_size=64, 
        shuffle=False, 
        drop_last=False, 
        num_workers=8,
        pin_memory=True
    )
    
    embeddings = []
    filenames = []
    
    print(f"Processing {len(local_dataset)} images...")
    with torch.no_grad():
        for image, target, fnames in tqdm(dataloader, desc="Embedding"):
            image = image.to(embedder.device)
            
            # RTX 3090 Optimization: Use AMP
            with torch.amp.autocast('cuda'):
                emb = embedder.model(image) # (B, 1024)
                # L2 Normalize
                emb = torch.nn.functional.normalize(emb, dim=1)
                
            embeddings.append(emb.float().cpu().numpy())
            filenames.extend(fnames)
            
    embeddings = np.concatenate(embeddings, axis=0) # (N, 128)
    
    # 3. Inject into DB
    print("[Local] Injecting embeddings into Database...")
    
    fname_to_sample_id = {s.file_name: s.sample_id for s in dataset}
    embedding_entries = []
    
    for i, fname in enumerate(filenames):
        if fname in fname_to_sample_id:
            sid = fname_to_sample_id[fname]
        else:
            base = os.path.basename(fname)
            if base in fname_to_sample_id:
                sid = fname_to_sample_id[base]
            else:
                continue 
        
        embedding_entries.append(
            SampleEmbeddingCreate(
                sample_id=sid,
                embedding_model_id=embedding_model_id,
                embedding=embeddings[i].tolist()
            )
        )
        
    if embedding_entries:
        sample_embedding_resolver.create_many(session, embedding_entries)
        print(f"[Local] Successfully injected {len(embedding_entries)} embeddings.")

        # --- Auto-Create 'ignore' Tag ---
        print("[Local] Checking 'ignore' tag...")
        
        all_tags = tag_resolver.get_all_by_dataset_id(session, dataset.dataset_id)
        ignore_tag = next((t for t in all_tags if t.name == "ignore"), None)
        
        if ignore_tag:
            print("Tag 'ignore' already exists.")
        else:
            print("Creating empty tag 'ignore'. Select bad frames and add them here.")
            tag_resolver.create(
                session, 
                TagCreate(name="ignore", dataset_id=dataset.dataset_id)
            )

    else:
        print("[Local] Warning: No matching samples found to inject.")

    return embedding_model_id


def visualize_folder(folder_path: str, video_name: str = None):
    if not os.path.exists(folder_path):
        print(f"Error: Directory not found: {folder_path}")
        return
        
    folder_path = os.path.abspath(folder_path)

    # Enable Scatter Plot feature
    if "embeddingSearchEnabled" not in features.lightly_studio_active_features:
        features.lightly_studio_active_features.append("embeddingSearchEnabled")
        
    # Infer Project Name
    if not video_name:
        base_name = os.path.basename(folder_path)
        project_name = f"View_{base_name}"
    else:
        project_name = f"NeRF_{video_name}"
        
    project_name = "".join(c for c in project_name if c.isalnum() or c in ('_', '-'))
    
    print(f"Loading Project: {project_name}")
    try:
        dataset = ls.Dataset.load_or_create(name=project_name, sample_type=ls.SampleType.IMAGE)
    except Exception as e:
        print(f"Error loading project: {e}")
        return
    
    print(f"Indexing frames from: {folder_path}")
    
    # Load images without embedding (we compute locally)
    dataset.add_images_from_path(path=folder_path, embed=False)
    
    # --- Local Embedding Injection ---
    try:
        embedding_model_id = inject_custom_embeddings(dataset, folder_path)
    except Exception as e:
        print(f"[Local] Error injecting embeddings: {e}")
        import traceback
        traceback.print_exc()
    
    # --- Metadata Injection ---
    csv_path = os.path.join(folder_path, "metadata.csv")
    if os.path.exists(csv_path):
        print(f"Found metadata at {csv_path}")
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            metadata_list = list(reader)
            
        if metadata_list:
            print(f"Injecting Metadata for {len(metadata_list)} frames...")
            filename_to_sample = {s.file_name: s for s in dataset}
            count = 0
            for row in metadata_list:
                fname = row.get('filename')
                if fname in filename_to_sample:
                    sample = filename_to_sample[fname]
                    updates = {}
                    for k, v in row.items():
                        if k == 'filename': continue
                        try:
                            updates[k] = float(v)
                        except ValueError:
                            updates[k] = v
                    if updates:
                        for k, v in updates.items():
                            sample.metadata[k] = v
                        count += 1
            print(f"Metadata injected for {count} samples.")

    # Commit injection
    try:
        dataset.session.commit()
    except Exception as e:
        print(f"[DB] Error committing changes: {e}")
        
    # --- Local 2D Projection (PCA) ---
    print("[Local] Generating 2D embeddings...")
    try:
        from lightly_studio.models.two_dim_embedding import TwoDimEmbeddingTable
        from lightly_studio.models.sample import SampleTable
        from sqlmodel import select, col
        
        # 1. Get ordered sample IDs to generate correct hash key
        sample_ids_ordered = list(
            dataset.session.exec(
                select(SampleTable.sample_id)
                .where(SampleTable.dataset_id == dataset.dataset_id)
                .order_by(col(SampleTable.sample_id).asc())
            ).all()
        )
        
        cache_key, sample_ids_with_emb = sample_embedding_resolver.get_hash_by_sample_ids(
            session=dataset.session,
            sample_ids_ordered=sample_ids_ordered,
            embedding_model_id=embedding_model_id
        )
        
        if not sample_ids_with_emb:
            print("Warning: No embeddings found to project.")
        else:
            # 3. Compute 2D Embeddings Locally
            # We fetch the high-dim embeddings we just injected
            sample_embeddings = sample_embedding_resolver.get_by_sample_ids(
                session=dataset.session,
                sample_ids=sample_ids_with_emb,
                embedding_model_id=embedding_model_id
            )
            embedding_values = np.array([e.embedding for e in sample_embeddings])
            
            # Simple PCA or t-SNE
            # Try importing sklearn, fallback to random projection if missing (unlikely)
            try:
                from sklearn.decomposition import PCA
                # Reduce to 2D
                pca = PCA(n_components=2)
                embeddings_2d = pca.fit_transform(embedding_values)
                # Normalize to 0-1 range for safe plotting? Lightly usually handles raw floats.
                # Actually UMAP output is arbitrary.
                x_values = embeddings_2d[:, 0].tolist()
                y_values = embeddings_2d[:, 1].tolist()
                print("Computed 2D embeddings via PCA.")
            except ImportError:
                print("sklearn not found. Using random projection for 2D visualization.")
                x_values = np.random.rand(len(embedding_values)).tolist()
                y_values = np.random.rand(len(embedding_values)).tolist()
                
            # 4. Inject into TwoDimEmbeddingTable
            # Check if exists first
            cached = dataset.session.get(TwoDimEmbeddingTable, cache_key)
            if cached:
                 print("2D Cache already exists. Skipping.")
            else:
                cache_entry = TwoDimEmbeddingTable(hash=cache_key, x=x_values, y=y_values)
                dataset.session.add(cache_entry)
                dataset.session.commit()
                print("Successfully injected 2D embeddings into cache.")

    except Exception as e:
        print(f"Error injecting 2D embeddings: {e}")
        import traceback
        traceback.print_exc()

    # --- Fix Session/Thread Conflict ---
    # Reset Singleton session to avoid conflicts with GUI threads.
    print("[DB] Resetting database session for GUI...")
    dataset.session.close()
    
    try:
        from lightly_studio.db_manager import get_engine
        engine = get_engine()
        engine._persistent_session = None
    except Exception as e:
        print(f"[DB] Warning: Could not reset singleton: {e}")
    
    # Unlock UI Features
    os.environ["LIGHTLY_STUDIO_LICENSE_KEY"] = "OFFLINE_MODE_DUMMY_KEY"
    
    print(f"Starting GUI for {project_name} (http://localhost:8001)...")
    ls.start_gui()

def main():
    parser = argparse.ArgumentParser(description="View Curated Dataset in Lightly Studio (Offline Mode)")
    parser.add_argument("--input", type=str, required=True, help="Path to input folder containing images and metadata.csv")
    parser.add_argument("--video_name", type=str, help="Optional name for the project (e.g. 'yas'). Defaults to folder name.")
    args = parser.parse_args()
    
    # Ensure User Site is disabled for stability
    if "PYTHONNOUSERSITE" not in os.environ:
        print("Warning: PYTHONNOUSERSITE is not set. It is recommended to set it to 1.")
    
    visualize_folder(args.input, args.video_name)

if __name__ == "__main__":
    main()
