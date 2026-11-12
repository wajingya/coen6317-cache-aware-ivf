import faiss
from pathlib import Path


class IVFIndex:
    def __init__(self, dimension: int, nlist: int):
        """Initialize the IVFIndex"""
        self.dimension = dimension
        self.nlist = nlist
        self.quantizer = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFFlat(
                    self.quantizer,
                    self.dimension,
                    self.nlist,
                    faiss.METRIC_L2
                )

    def build(self, vectors) -> None:
        """Train and populate the index"""
        self.index.train(vectors)
        self.index.add(vectors)

    def save(self, file_path: str) -> None:
        """Save index to the target path"""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(p))

    def load(self, file_path: str) -> None:
        """Load the target index and update the relating attributes"""
        self.index = faiss.read_index(file_path)
        self.dimension = self.index.d
        self.nlist = self.index.nlist
        self.quantizer = self.index.quantizer

    def select_clusters(self, queries, nprobe: int):
        """Select the nprobe nearest Clusters for each Query Vector"""
        distances, cluster_ids = self.index.quantizer.search(queries, nprobe)
        return distances, cluster_ids
