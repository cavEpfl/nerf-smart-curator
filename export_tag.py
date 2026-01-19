import argparse
import os
import shutil
import sys
from tqdm import tqdm

# Ensure local imports work if needed, though this relies on installed 'lightly_studio'
import lightly_studio as ls
from lightly_studio.resolvers import tag_resolver

def export_tag(project_name, tag_name, output_dir, input_dir):
    """
    Exports images associated with a specific Tag in Lightly Studio directly from the database.
    """
    # 1. Connect to Database ...
    print(f"Loading project: {project_name}")
    try:
        dataset = ls.Dataset.load_or_create(name=project_name, sample_type=ls.SampleType.IMAGE)
    except Exception as e:
        print(f"Error loading project DB: {e}")
        return

    session = dataset.session

    # 2. Find Tag
    print(f"Looking for tag: '{tag_name}'...")
    tags = tag_resolver.get_all_by_dataset_id(session, dataset.dataset_id)
    target_tag = next((t for t in tags if t.name == tag_name), None)

    if not target_tag:
        print(f"Error: Tag '{tag_name}' not found.")
        print("Available tags:", [t.name for t in tags])
        return

    # 3. Get Samples to Export
    print(f"Retrieving all samples from dataset...")
    all_sample_items = list(dataset) 
    all_ids = {s.sample_id for s in all_sample_items}
    print(f"Total dataset size: {len(all_ids)} images.")

    # Get Ignored Samples
    ignored_ids = set()
    if target_tag:
        ignored_ids = {s.sample_id for s in target_tag.samples}
        print(f"Found tag '{tag_name}' with {len(ignored_ids)} images to ignore.")
    else:
        print(f"Tag '{tag_name}' not found. Assuming NO images to ignore.")

    # Compute valid set
    export_ids = all_ids - ignored_ids
    print(f"Exporting {len(export_ids)} images...")

    # 4. Export
    os.makedirs(output_dir, exist_ok=True)
    
    id_to_filename = {s.sample_id: s.file_name for s in all_sample_items}
    
    count = 0
    # Resolve input directory
    if input_dir:
        input_dir = os.path.abspath(input_dir)
        
    for sid in tqdm(export_ids, desc="Exporting"):
        fname = id_to_filename.get(sid)
        if not fname:
            continue
            
        # Resolve Path:
        # DB usually stores relative filename "frame_001.png"
        src_path = fname
        if input_dir and not os.path.isabs(fname):
            src_path = os.path.join(input_dir, fname)
            
        if not os.path.exists(src_path):
            print(f"Warning: File missing: {src_path}")
            continue
            
        dst_name = os.path.basename(src_path)
        dst_path = os.path.join(output_dir, dst_name)
        
        shutil.copy2(src_path, dst_path)
        count += 1
        
    print(f"Done. Copied {count} images to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Export Lightly Studio Dataset (Excluding Tag)")
    parser.add_argument("--input", type=str, required=True, help="Path to input folder (e.g. ./output_v3)")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--project", type=str, help="Project name. Defaults to 'View_<input_folder_name>' if not set.")
    parser.add_argument("--tag", type=str, default="ignore", help="Tag name to IGNORE/EXCLUDE (default: ignore)")
    
    args = parser.parse_args()
    
    # Auto-Derive Project Name if not provided
    if not args.project:
        input_path = os.path.abspath(args.input)
        base_name = os.path.basename(input_path)
        project_name = f"View_{base_name}"
        project_name = "".join(c for c in project_name if c.isalnum() or c in ('_', '-'))
        print(f"Auto-derived project name: {project_name}")
    else:
        project_name = args.project
    
    export_tag(project_name, args.tag, args.output, args.input)

if __name__ == "__main__":
    main()
