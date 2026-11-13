import faiss
import numpy as np
from pathlib import Path

class PostingListStorage:
    def __init__(self, storage_dir: str):
        """
        Initialize the PostingListStorage object with storage_dir, 
        identify the directory which the extracted Posting list should be stored at.
        """
        self.storage_dir = storage_dir

    def extract_posting_list(self, index, cluster_id: int):
        """Posting List Extraction """
        inverted_lists = index.invlists
        list_size = inverted_lists.list_size(cluster_id)

        # Verify empty cluster
        if list_size == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, index.d), dtype=np.float32)
            )
        
        vector_ids = faiss.rev_swig_ptr(
            inverted_lists.get_ids(cluster_id), # The pointer whch points to the vector IDs in the Posting List
            list_size # Check how many IDs needed to be read
        ).copy()

        encoded_vector_codes = faiss.rev_swig_ptr(
            inverted_lists.get_codes(cluster_id),
            list_size * index.code_size
        ).copy()

        float_vector_codes = encoded_vector_codes.view(np.float32)
        vector_codes = float_vector_codes.reshape(list_size, index.d)

        return vector_ids, vector_codes

    def save_posting_list(self, cluster_id: int, vector_ids, vectors) -> None:
        """Disk storage"""
        p = Path(self.storage_dir)
        p.mkdir(parents=True, exist_ok=True)
        file_name = f"cluster_{cluster_id}.npz"
        file_path = p / file_name

        np.savez(str(file_path), vector_ids=vector_ids, vectors=vectors)

    def load_posting_list(self, cluster_id: int):
        """Posting List Loading"""
        file_name = f"cluster_{cluster_id}.npz"
        file_path = Path(self.storage_dir) / file_name

        with np.load(file_path, allow_pickle=False) as data:
            vector_ids = data["vector_ids"]
            vectors = data["vectors"]

        return vector_ids, vectors

