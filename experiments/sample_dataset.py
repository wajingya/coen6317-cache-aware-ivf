import argparse
import tarfile
from pathlib import Path

import numpy as np


def sample_fvecs_from_archive(
        archive_path: Path,
        member_name: str,
        output_path: Path,
        sample_size: int,
        seed: int,
) -> None:
    # TODO: Implement archive reading and reproducible sampling.
    with tarfile.open(archive_path, mode="r:gz") as archive:
        member = archive.getmember(member_name)

        with archive.extractfile(member) as file:
            header = file.read(4)
            dimension = int(np.frombuffer(header, dtype="<i4")[0])

            # Return to the beginning of the first vector record.
            file.seek(0)

            # Calculate the total number of vectors.
            bytes_per_vector = 4 + dimension * 4
            total_vectors = member.size // bytes_per_vector

            # Validate the requested sample size.
            if not 0 < sample_size <= total_vectors:
                raise ValueError("Invalid sample size.")

            # Generate reproducible random indices without replacement.
            rng = np.random.default_rng(seed)
            selected_indices = np.sort(
                rng.choice(total_vectors, size=sample_size, replace=False)
            )

            print(f"Total vectors: {total_vectors}")
            print(f"Selected_vectors: {len(selected_indices)}")
            print(f"Unique indices: {len(np.unique(selected_indices))}")

            print(f"Archive member: {member_name}")
            print(f"Vector dimension: {dimension}")
            print(f"Uncompressed size: {member.size} bytes")

            # Allocate memory only for the selected vectors.
            sample_vectors = np.empty(
                (sample_size, dimension), dtype=np.float32
            )

            current_index = 0

            for output_index, target_index in enumerate(selected_indices):
                # Skip unselected vectors in the decompressed stream.
                skip_bytes = (
                    int(target_index) - current_index
                ) * bytes_per_vector

                if skip_bytes > 0:
                    file.seek(skip_bytes, 1)

                # Read the selected vector record.
                record = file.read(bytes_per_vector)

                if len(record) != bytes_per_vector:
                    raise ValueError("Unexpected end of vector data.")

                # Validate the dimension stored in this record
                record_dimension = int(
                    np.frombuffer(record[:4], dtype="<i4")[0]
                )

                if record_dimension != dimension:
                    raise ValueError("Inconsistent vector dimensions.")

                # Extract the vector values.
                sample_vectors[output_index] = np.frombuffer(
                    record[4:], dtype="<f4"
                )

                current_index = int(target_index) + 1

            print(f"Sampled array shape: {sample_vectors.shape}")
            print(f"Sampled array dtype: {sample_vectors.dtype}")

            # Validate sampled vector values before saving.
            if not np.isfinite(sample_vectors).all():
                raise ValueError("Sampled vectors contain NaN or infinity.")

            # Create the output directory.
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save the sampled vectors.
            np.save(output_path, sample_vectors)

            # Save original row indices for reproducibility.
            indices_path = output_path.with_name(
                f"{output_path.stem}_indices.npy"
            )
            np.save(indices_path, selected_indices)

            print(f"Saved vectors to: {output_path}")
            print(f"Saved indices to: {indices_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample vectors directly from a compressed dataset."
    )

    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--member", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    sample_fvecs_from_archive(
        archive_path=args.archive,
        member_name=args.member,
        output_path=args.output,
        sample_size=args.sample_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()