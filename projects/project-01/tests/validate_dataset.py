import zipfile
from pathlib import PurePosixPath

zip_path = "data/raw/Class1.zip"
label_path = "Class1/Train/Label/Labels.txt"

with zipfile.ZipFile(zip_path, "r") as archive:
    files = set(archive.namelist())

    with archive.open(label_path) as file:
        lines = file.read().decode("utf-8").splitlines()

    missing_images = []
    missing_masks = []
    defective = 0
    non_defective = 0

    for line in lines[1:]:
        fields = line.split()

        if len(fields) != 5:
            continue

        image_name = fields[2]
        label = int(fields[1])
        mask_name = fields[4]

        image_path = f"Class1/Train/{image_name}"

        if image_path not in files:
            missing_images.append(image_path)

        if label == 1:
            defective += 1
            mask_path = f"Class1/Train/Label/{mask_name}"

            if mask_path not in files:
                missing_masks.append(mask_path)
        else:
            non_defective += 1

print("Dataset validation results")
print("---------------------------")
print(f"Non-defective images: {non_defective}")
print(f"Defective images: {defective}")
print(f"Total labelled images: {defective + non_defective}")
print(f"Missing images: {len(missing_images)}")
print(f"Missing masks: {len(missing_masks)}")

if missing_images:
    print("Missing image examples:", missing_images[:5])

if missing_masks:
    print("Missing mask examples:", missing_masks[:5])
