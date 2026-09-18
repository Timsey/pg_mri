
from pathlib import Path
import shutil
import sys


# GitHub repository
REPO_DIR = Path(__file__).resolve().parent.parent.parent

# where the FastMRI archives/data are stored on the LIACS machine
FASTMRI_DIR = Path("/local/s3617238-SADRL-pg_mri/fastmri_downloads")

# where selected files will be copied
DATA_DIR = Path("/local/s3617238-SADRL-pg_mri/data")

# existing split files
SPLITS = {
    "singlecoil_train": REPO_DIR / "data_splits" / "knee_splits" / "knee_train.txt",
    "singlecoil_val": REPO_DIR / "data_splits" / "knee_splits" / "knee_val.txt",
    "singlecoil_test": REPO_DIR / "data_splits" / "knee_splits" / "knee_test.txt",
}

print("REPO_DIR:", REPO_DIR)
print("FASTMRI_DIR:", FASTMRI_DIR)
print("DATA_DIR:", DATA_DIR)


# read filenames from a split file

def read_split_file(split_file):
    with open(split_file, "r") as f:
        return {
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        }



# find files inside the FastMRI directory

def find_h5_files():
    print(f"Searching for .h5 files in:\n  {FASTMRI_DIR}\n")

    files = {}

    for path in FASTMRI_DIR.rglob("*.h5"):
        files[path.name] = path

    print(f"Found {len(files)} unique .h5 filenames.\n")

    return files

# --- main ---

def main():

    if not FASTMRI_DIR.exists():
        print(f"ERROR: FastMRI directory does not exist:")
        print(f"  {FASTMRI_DIR}")
        sys.exit(1)

    # read all requested filenames first
    requested = {}

    for destination, split_file in SPLITS.items():

        if not split_file.exists():
            print(f"ERROR: Split file does not exist:")
            print(f"  {split_file}")
            sys.exit(1)

        filenames = read_split_file(split_file)
        requested[destination] = filenames

        print(f"{destination}: {len(filenames)} files requested")

    print()

    # find available h5 files
    available = find_h5_files()

    
    # check that EVERY requested file exists
    
    missing = {}

    for destination, filenames in requested.items():

        missing_files = [
            filename
            for filename in filenames
            if filename not in available
        ]

        if missing_files:
            missing[destination] = missing_files

    if missing:
        print("ERROR: Some requested files could not be found.\n")

        for destination, filenames in missing.items():
            print(f"{destination}:")
            for filename in filenames:
                print(f"  {filename}")

        print("\nNothing has been copied.")
        sys.exit(1)

    
    # if everything exists, copy the files

    print("All requested files were found.")
    print("Starting copy...\n")

    for destination, filenames in requested.items():

        destination_dir = DATA_DIR / destination
        destination_dir.mkdir(parents=True, exist_ok=True)

        print(f"Copying {destination}...")

        for filename in sorted(filenames):

            source = available[filename]
            target = destination_dir / filename

            print(f"  {filename}")

            shutil.copy2(source, target)

    print("\nDone!")
    print(f"\nData copied to:")
    print(f"  {DATA_DIR}")

    
    # print final sizes
    
    print("\nFinal data sizes:")

    for destination in requested:
        folder = DATA_DIR / destination

        total_size = sum(
            file.stat().st_size
            for file in folder.glob("*.h5")
        )

        size_gb = total_size / (1024 ** 3)

        print(f"  {destination}: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()

