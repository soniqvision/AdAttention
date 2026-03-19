"""Download pre-trained TranSalNet weights from Google Drive."""

import os
import sys

def download_weights():
    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        os.system(f"{sys.executable} -m pip install gdown")
        import gdown

    weights_dir = os.path.join(os.path.dirname(__file__), "models", "transalnet", "pretrained_models")
    os.makedirs(weights_dir, exist_ok=True)

    files = {
        "TranSalNet_Dense.pth": "1JVTYq5UE6Q0OHoOVoXWF5WW5w42jlM1T",
        "TranSalNet_Res.pth": "14czAAQQcRLGeiddPOM6AaTJTieu6QiHy",
        "densenet161-8d451a50.pth": "1IZ8EtoM7Ui8QA_MlX7lqcIhusLa3ddl6",
        "resnet50-0676ba61.pth": "1AdTljzE3tvTIgTxWCEdf0g9ZWt68RCVD",
    }

    for filename, file_id in files.items():
        output_path = os.path.join(weights_dir, filename)
        if os.path.exists(output_path):
            print(f"[OK] {filename} already exists")
            continue

        print(f"[DOWNLOADING] {filename}...")
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, output_path, quiet=False)

        if os.path.exists(output_path):
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"[OK] {filename} ({size_mb:.1f} MB)")
        else:
            print(f"[FAIL] Could not download {filename}")

    print("\nDone! Weights saved to:", weights_dir)


if __name__ == "__main__":
    download_weights()
