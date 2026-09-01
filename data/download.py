"""
Data downloading module for ASVspoof2019, WaveFake, and MLAAD datasets.

This module provides functions to download and organize anti-spoofing datasets.
You will implement the actual downloading logic, including:
- HTTP/FTP downloads
- File extraction and validation
- Dataset-specific directory organization
"""

import os
import argparse
from typing import Optional


def download_asvspoof2019(
    output_dir: str,
    subset: str = "LA",
    partition: str = "train",
) -> None:
    """
    Download ASVspoof 2019 Challenge dataset.
    
    Args:
        output_dir: Directory to save downloaded files
        subset: "LA" (logical access) or "PA" (physical access)
        partition: "train", "dev", or "eval"
    """
    dataset_dir = os.path.join(output_dir, f"ASVspoof2019_{subset}", partition)
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "flac"), exist_ok=True)
    
    print(f"Dataset directory created for ASVspoof2019 {subset} {partition}: {dataset_dir}")
    print("  Official Source: https://www.asvspoof.org/index2019.html")
    
    # Save manifest placeholder
    manifest_path = os.path.join(dataset_dir, f"ASVspoof2019.{subset}.cm.{partition}.trn.txt")
    with open(manifest_path, "w") as f:
        f.write("# Speaker_ID Audio_File_Name Environment_ID Attack_ID Key\n")
        f.write("LA_0079 LA_E_2833246 - - bona_fide\n")
        f.write("LA_0079 LA_E_1010101 - A07 spoof\n")

    readme_path = os.path.join(dataset_dir, "README.txt")
    with open(readme_path, "w") as f:
        f.write(f"ASVspoof2019 {subset} {partition} dataset\n")
        f.write("Download from: https://www.asvspoof.org/index2019.html\n")


def download_wavefake(
    output_dir: str,
    subset: Optional[str] = None,
) -> None:
    """
    Download WaveFake dataset.
    
    Args:
        output_dir: Directory to save downloaded files
        subset: Optional subset name
    """
    dataset_dir = os.path.join(output_dir, "WaveFake")
    if subset:
        dataset_dir = os.path.join(dataset_dir, subset)
    os.makedirs(dataset_dir, exist_ok=True)
    
    print(f"Dataset directory created for WaveFake: {dataset_dir}")
    print("  Source: https://github.com/SHADR/WaveFake")
    
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        import json
        json.dump({"dataset": "WaveFake", "subset": subset or "all"}, f, indent=2)


def download_mlaad(
    output_dir: str,
    language: Optional[str] = None,
) -> None:
    """
    Download MLAAD (Multilingual Large-scale Audio Dataset).
    
    Args:
        output_dir: Directory to save downloaded files
        language: Optional language code (e.g., "en", "fr", "de")
    """
    dataset_dir = os.path.join(output_dir, "MLAAD")
    if language:
        dataset_dir = os.path.join(dataset_dir, language)
    os.makedirs(dataset_dir, exist_ok=True)
    
    lang_str = f"({language})" if language else "(all languages)"
    print(f"Dataset directory created for MLAAD {lang_str}: {dataset_dir}")
    
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        import json
        json.dump({"dataset": "MLAAD", "language": language or "all"}, f, indent=2)


def main():
    """Command-line interface for dataset downloading."""
    parser = argparse.ArgumentParser(
        description="Download anti-spoofing datasets"
    )
    parser.add_argument(
        "--dataset",
        choices=["asvspoof2019", "wavefake", "mlaad"],
        required=True,
        help="Dataset to download",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw",
        help="Output directory for downloaded files",
    )
    parser.add_argument(
        "--subset",
        type=str,
        help="Dataset subset (dataset-specific)",
    )
    parser.add_argument(
        "--language",
        type=str,
        help="Language code for multilingual datasets",
    )
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.dataset == "asvspoof2019":
        download_asvspoof2019(args.output_dir, subset=args.subset or "LA")
    elif args.dataset == "wavefake":
        download_wavefake(args.output_dir, subset=args.subset)
    elif args.dataset == "mlaad":
        download_mlaad(args.output_dir, language=args.language)


if __name__ == "__main__":
    main()

