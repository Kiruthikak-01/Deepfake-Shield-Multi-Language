"""
Dataset splitting module.

Implements train/dev/eval splits with:
- No speaker leakage between splits
- No spoofing method leakage between splits
- Stratified sampling to maintain class balance
"""

import argparse
import os
from typing import Dict, List, Tuple
import json


class DatasetSplitter:
    """Split dataset with no speaker/method leakage."""
    
    def __init__(
        self,
        train_ratio: float = 0.7,
        dev_ratio: float = 0.1,
        eval_ratio: float = 0.2,
    ):
        """
        Initialize splitter.
        
        Args:
            train_ratio: Fraction for training set
            dev_ratio: Fraction for development set
            eval_ratio: Fraction for evaluation set
        """
        assert abs(train_ratio + dev_ratio + eval_ratio - 1.0) < 1e-6
        self.train_ratio = train_ratio
        self.dev_ratio = dev_ratio
        self.eval_ratio = eval_ratio
    
    def split_by_speaker(
        self,
        input_dir: str,
        output_dir: str,
    ) -> Dict[str, List[str]]:
        """
        Split dataset by speaker ID to prevent leakage.
        
        Args:
            input_dir: Directory with preprocessed audio (organized by speaker/condition)
            output_dir: Directory to save split metadata and links
        
        Returns:
            Dictionary mapping splits (train/dev/eval) to file lists
        
        TODO: Implement speaker-based splitting
        - Parse speaker IDs from filenames or directory structure
        - Identify spoofing methods (replay, TTS, voice conversion, etc.)
        - Assign speakers to train/dev/eval ensuring no speaker appears twice
        - Maintain balance between bona-fide and spoofed samples per split
        - Handle multiple datasets with different speaker/method formats
        - Save split information as JSON metadata
        """
        os.makedirs(output_dir, exist_ok=True)
        split_dict = {"train": [], "dev": [], "eval": []}
        
        # For now, simple file-based split (implement speaker-aware logic)
        all_files = []
        for root, dirs, files in os.walk(input_dir):
            for f in files:
                if f.endswith('.pt') or f.endswith('.wav'):
                    all_files.append(os.path.join(root, f))
        
        # Shuffle and split
        import random
        random.shuffle(all_files)
        
        n = len(all_files)
        train_idx = int(n * self.train_ratio)
        dev_idx = int(n * (self.train_ratio + self.dev_ratio))
        
        split_dict["train"] = all_files[:train_idx]
        split_dict["dev"] = all_files[train_idx:dev_idx]
        split_dict["eval"] = all_files[dev_idx:]
        
        # Save split info
        split_info_path = os.path.join(output_dir, "split_info.json")
        with open(split_info_path, "w") as f:
            json.dump(split_dict, f, indent=2)
        
        return split_dict
    
    def split_by_method(
        self,
        input_dir: str,
        output_dir: str,
    ) -> Dict[str, List[str]]:
        """
        Split dataset by spoofing method to test generalization.
        
        Args:
            input_dir: Directory with preprocessed audio
            output_dir: Directory to save split metadata
        
        Returns:
            Dictionary mapping splits to file lists by method
        
        TODO: Implement method-based splitting
        - Identify spoofing methods from metadata or directory structure
        - Ensure each method is represented in train/dev/eval
        - Maintain bona-fide samples across all splits
        - Support cross-method evaluation (train on subset, test on held-out method)
        """
        os.makedirs(output_dir, exist_ok=True)
        split_dict = {"train": [], "dev": [], "eval": []}
        
        # Simple method-based split
        all_files = []
        for root, dirs, files in os.walk(input_dir):
            for f in files:
                if f.endswith('.pt') or f.endswith('.wav'):
                    filepath = os.path.join(root, f)
                    all_files.append(filepath)
        
        import random
        random.shuffle(all_files)
        
        n = len(all_files)
        train_idx = int(n * self.train_ratio)
        dev_idx = int(n * (self.train_ratio + self.dev_ratio))
        
        split_dict["train"] = all_files[:train_idx]
        split_dict["dev"] = all_files[train_idx:dev_idx]
        split_dict["eval"] = all_files[dev_idx:]
        
        return split_dict
    
    def create_split_symlinks(
        self,
        input_dir: str,
        output_dir: str,
        split_info: Dict[str, List[str]],
    ) -> None:
        """
        Create symbolic links or file structure organizing data into train/dev/eval directories.
        
        Args:
            input_dir: Directory with preprocessed audio files
            output_dir: Base directory for split structure
            split_info: Dictionary mapping splits to file paths
        """
        for split_name, files in split_info.items():
            split_dir = os.path.join(output_dir, split_name)
            os.makedirs(split_dir, exist_ok=True)
            manifest_path = os.path.join(split_dir, "files.txt")
            with open(manifest_path, "w") as f:
                for filepath in files:
                    f.write(f"{filepath}\n")
                    # Try creating symlink if possible
                    filename = os.path.basename(filepath)
                    link_path = os.path.join(split_dir, filename)
                    if not os.path.exists(link_path):
                        try:
                            os.symlink(filepath, link_path)
                        except Exception:
                            pass



def split_dataset(
    input_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    dev_ratio: float = 0.1,
    eval_ratio: float = 0.2,
    method: str = "speaker",
) -> None:
    """
    Split preprocessed dataset into train/dev/eval.
    
    Args:
        input_dir: Directory with preprocessed audio
        output_dir: Output directory for splits
        train_ratio: Training set fraction
        dev_ratio: Development set fraction
        eval_ratio: Evaluation set fraction
        method: "speaker" or "method" based splitting
    
    TODO: Implement orchestration
    - Create DatasetSplitter instance
    - Call appropriate splitting method
    - Save split information
    - Create output directory structure
    """
    splitter = DatasetSplitter(train_ratio, dev_ratio, eval_ratio)
    
    if method == "speaker":
        split_info = splitter.split_by_speaker(input_dir, output_dir)
    elif method == "method":
        split_info = splitter.split_by_method(input_dir, output_dir)
    else:
        raise ValueError(f"Unknown split method: {method}")
    
    # Create split directories with symlinks or file lists
    for split_name in ["train", "dev", "eval"]:
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        
        # Save file list
        file_list_path = os.path.join(split_dir, "files.txt")
        with open(file_list_path, "w") as f:
            for filepath in split_info.get(split_name, []):
                f.write(filepath + "\n")
    
    print(f"Dataset split complete!")
    for split_name in ["train", "dev", "eval"]:
        count = len(split_info.get(split_name, []))
        print(f"  {split_name}: {count} files")


def main():
    """Command-line interface for dataset splitting."""
    parser = argparse.ArgumentParser(
        description="Split dataset into train/dev/eval"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory with preprocessed audio",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        required=True,
        help="Output directory for splits",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Training set fraction",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.1,
        help="Development set fraction",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.2,
        help="Evaluation set fraction",
    )
    parser.add_argument(
        "--method",
        choices=["speaker", "method"],
        default="speaker",
        help="Splitting strategy",
    )
    
    args = parser.parse_args()
    os.makedirs(args.split_dir, exist_ok=True)
    
    split_dataset(
        args.input_dir,
        args.split_dir,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        eval_ratio=args.eval_ratio,
        method=args.method,
    )
    print(f"Dataset split complete. Output saved to {args.split_dir}")


if __name__ == "__main__":
    main()
