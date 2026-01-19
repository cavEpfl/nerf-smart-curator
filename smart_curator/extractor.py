import cv2
import os
import queue
import threading
from tqdm import tqdm
from typing import List, Dict, Any

class Extractor:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        # Limit queue to ~1GB of frames (approx 20 4K frames) to avoid OOM
        self.write_queue = queue.Queue(maxsize=20)
        self.stop_event = threading.Event()
        self.writer_thread = threading.Thread(target=self._writer_worker)

    def _writer_worker(self):
        while not self.stop_event.is_set() or not self.write_queue.empty():
            try:
                item = self.write_queue.get(timeout=0.1)
                path, frame = item
                # Save as uncompressed PNG (Fastest encoding)
                cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
                self.write_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error writing frame: {e}")

    def extract(self, video_path: str, selected_metadata: List[Dict[str, Any]]):
        """
        Extracts selected frames from the video.
        Uses an asynchronous writer to maintain high throughput.
        """
        print(f"Extracting {len(selected_metadata)} frames to {self.output_dir}...")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
             print(f"Error: Could not open {video_path}")
             return

        # Start writer thread
        self.writer_thread.start()

        last_idx = -1
        
        # Optimize seeking: Use cap.grab() for small gaps to avoid slow cap.set() seeking
        SEEK_THRESHOLD = 50 

        try:
            for i, meta in tqdm(enumerate(selected_metadata), total=len(selected_metadata)):
                idx = meta['frame_idx']
                
                # Determine how to reach the target frame
                current_pos = last_idx + 1 
                
                if idx == current_pos:
                    pass 
                elif idx > current_pos and (idx - current_pos) < SEEK_THRESHOLD:
                    # Small gap: skip frames using grab()
                    for _ in range(idx - current_pos):
                        cap.grab()
                else:
                    # Large gap or backwards: use seek
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                
                # Read the actual frame
                ret, frame = cap.read()
                last_idx = idx 
                
                if not ret:
                    print(f"Warning: Could not read frame {idx}")
                    continue
                    
                filename = f"frame_{idx:05d}.png"
                output_path = os.path.join(self.output_dir, filename)
                
                # Push to writer queue (May block if queue is full, preventing Reading from outpacing Writing)
                self.write_queue.put((output_path, frame))
                
                meta['filename'] = filename
        
        finally:
            cap.release()
            
            # Signal writer to finish
            self.stop_event.set()
            print("Video reading complete. Waiting for disk writes to finish...")
            self.writer_thread.join()
            print("Extraction complete.")
