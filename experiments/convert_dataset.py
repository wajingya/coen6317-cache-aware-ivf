import argparse
from pathlib import Path

import numpy as np


def convert_fvecs_to_npy(input_path: Path, output_path: Path) -> None:
    """Convert a TEXMEX .fvecs file into a NumPy .npy file."""

    raw = np.fromfile(input_path, dtype=np.int32)

    dimension = int(raw[0])
    vectors = raw.reshape(-1, dimension + 1)

    if not np.all(vectors[:, 0] == dimension):
        raise ValueError("Inconsistent vector dimensions in input file.")

    data = vectors[:, 1:].copy().view(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, data)

    print(f"Converted: {input_path}")
    print(f"Shape: {data.shape}")
    print(f"Dtype: {data.dtype}")
    print(f"Saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert vector datasets to NumPy format."
    )

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    convert_fvecs_to_npy(args.input, args.output)


if __name__ == "__main__":
    main()