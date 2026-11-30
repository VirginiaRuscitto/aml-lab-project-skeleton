import os
import shutil
import urllib.request
import zipfile


DATASET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"

DATASET_DIR = "dataset"
ZIP_PATH = os.path.join(DATASET_DIR, "tiny-imagenet-200.zip")
EXTRACTED_DIR = os.path.join(DATASET_DIR, "tiny-imagenet-200")


def download_dataset():

    os.makedirs(DATASET_DIR, exist_ok=True)

    # Download dataset if it is not already available
    if not os.path.exists(EXTRACTED_DIR):

        print("Downloading TinyImageNet...")

        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)

        print("Extracting dataset...")

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(DATASET_DIR)

        os.remove(ZIP_PATH)

    else:
        print("Dataset already downloaded.")

    # Organize validation images into class folders
    val_dir = os.path.join(EXTRACTED_DIR, "val")
    images_dir = os.path.join(val_dir, "images")
    annotations_file = os.path.join(val_dir, "val_annotations.txt")

    if os.path.exists(images_dir):

        print("Organizing validation dataset...")

        with open(annotations_file, "r") as f:

            for line in f:
                filename, class_name, *_ = line.strip().split("\t")

                class_dir = os.path.join(val_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)

                shutil.copyfile(
                    os.path.join(images_dir, filename),
                    os.path.join(class_dir, filename)
                )

        shutil.rmtree(images_dir)

    print("Dataset setup completed!")


if __name__ == "__main__":
    download_dataset()