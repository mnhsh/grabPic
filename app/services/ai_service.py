import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceEngine:
    def __init__(self):
        # We initialize the model. 'buffalo_l' is the standard pro-tier model.
        # It handles Detection, Alignment, and Recognition in one pass.
        self.app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def process_image(self, img_path: str):
        """
        Takes an image path, finds all faces, and returns their embeddings.
        """
        # Load image via OpenCV
        img = cv2.imread(img_path)
        if img is None:
            return None

        # The 'app.get' call does the detection and embedding extraction
        faces = self.app.get(img)
        
        face_data = []
        for face in faces:
            # We normalize the embedding so that 'Cosine Similarity' 
            # can be calculated via simple Dot Product later.
            face_data.append({
                "embedding": face.normed_embedding.tolist(),
                "bbox": face.bbox.astype(int).tolist(),
                "confidence": face.det_score
            })
            
        return face_data

# --- LOCAL TEST ---
if __name__ == "__main__":
    engine = FaceEngine()
    # Put a photo of yourself in the root folder named 'test.jpg'
    results = engine.process_image("test.jpeg")
    print(f"Detected {len(results)} faces.")
    if results:
        print(f"Vector Length: {len(results[0]['embedding'])}") # Should be 512
