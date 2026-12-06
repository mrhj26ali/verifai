"""Download SciFact dataset to the project directory."""
import urllib.request
import tarfile
import shutil
from pathlib import Path

# Get the project root directory (two levels up from this script)
PROJECT_ROOT = Path(__file__).parent.parent

# Define the target directory structure
DATA_DIR = PROJECT_ROOT / "data" / "scifact"
RAW_DIR = DATA_DIR / "raw"

# Check if data is already downloaded in the correct structure
if (RAW_DIR / "corpus.jsonl").exists():
    print("✓ SciFact dataset already exists in 'data/scifact/raw/'. Skipping download.")
else:
    print("Downloading SciFact dataset...")
    print("(This is ~6MB, it may take a moment depending on your connection)")
    
    TARBALL_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
    TARBALL_PATH = PROJECT_ROOT / "data.tar.gz"
    
    # Ensure the target directories exist
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download the tarball
    urllib.request.urlretrieve(TARBALL_URL, TARBALL_PATH)
    print("Download complete. Extracting...")
    
    # 1. Extract to a temporary directory to avoid Windows "move into itself" errors
    TEMP_DIR = PROJECT_ROOT / "_temp_extract"
    TEMP_DIR.mkdir(exist_ok=True)
    
    with tarfile.open(TARBALL_PATH, "r:gz") as tar:
        tar.extractall(path=TEMP_DIR)
    
    # 2. Find the actual folder that contains the dataset files (it might be named 'data' or 'scifact')
    source_dir = TEMP_DIR
    for item in TEMP_DIR.iterdir():
        if item.is_dir() and (item / "corpus.jsonl").exists():
            source_dir = item
            break
            
    # 3. Move all files from the extracted source to our RAW_DIR
    for item in source_dir.iterdir():
        shutil.move(str(item), str(RAW_DIR / item.name))
        
    # 4. Clean up the temporary directory and the downloaded tarball
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    if TARBALL_PATH.exists():
        TARBALL_PATH.unlink()
    
    print("✓ Done! SciFact dataset is successfully organized into 'data/scifact/raw/'.")