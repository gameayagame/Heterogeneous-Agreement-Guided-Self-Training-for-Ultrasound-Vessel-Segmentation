import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional

from networks import EfficientNetUNet, get_pidnet_s


PROJECT_DIR = Path(__file__).resolve().parent
SCALES = (224, 256, 288)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_models(checkpoint_dir, device):
    model_a = EfficientNetUNet(num_classes=2, pretrained=False)
    model_b = get_pidnet_s(num_classes=2)
    for model, filename in (
        (model_a, "model_a_global.pth"),
        (model_b, "model_b_local.pth"),
    ):
        weights = torch.load(checkpoint_dir / filename, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        model.to(device).eval()
    return model_a, model_b


@torch.inference_mode()
def foreground_probability(image, models, device):
    width, height = image.size
    inputs = []
    for scale in SCALES:
        resized = image.resize((scale, scale), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        inputs.append(torch.from_numpy(pixels)[None, None].to(device))

    probabilities = []
    for model in models:
        for inputs_at_scale in inputs:
            original = model(inputs_at_scale).softmax(dim=1)
            horizontal = model(inputs_at_scale.flip((3,))).softmax(dim=1).flip((3,))
            vertical = model(inputs_at_scale.flip((2,))).softmax(dim=1).flip((2,))
            mean = (original + horizontal + vertical) / 3.0
            probabilities.append(
                functional.interpolate(mean, (height, width), mode="bilinear", align_corners=True)
            )
    return (sum(probabilities) / len(probabilities))[0, 1].cpu().numpy()


def postprocess(probability, threshold, kernel_size):
    foreground = (probability > threshold).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    mask = np.zeros_like(foreground)
    if component_count > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        largest = sorted(range(1, component_count), key=areas.__getitem__, reverse=True)[:2]
        for label in largest:
            if areas[label] >= 0.1 * areas[largest[0]]:
                mask[labels == label] = 1
    if kernel_size:
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def main():
    checkpoints = json.loads((PROJECT_DIR / "checkpoints.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Segment ultrasound images with the trained A/B ensemble.")
    parser.add_argument("--dataset", choices=tuple(checkpoints), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder of images")
    parser.add_argument("--output", type=Path, required=True, help="Folder for PNG masks")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_DIR / "weights",
                        help="Root directory containing the dataset checkpoint folders")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0")
    args = parser.parse_args()

    candidates = sorted(args.input.iterdir()) if args.input.is_dir() else [args.input]
    images = [path for path in candidates if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        parser.error(f"No supported images found at {args.input}")
    destinations = [args.output / f"{path.stem}.png" for path in images]
    output_paths = {path.resolve() for path in destinations}
    if len(output_paths) != len(destinations):
        parser.error("Multiple input images would produce the same output filename")
    if output_paths.intersection(path.resolve() for path in images):
        parser.error("Choose an output directory that does not overwrite the input images")

    checkpoint_dir = args.weights_dir / args.dataset
    selection = checkpoints[args.dataset]
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    models = load_models(checkpoint_dir, device)

    args.output.mkdir(parents=True, exist_ok=True)
    for image_path, destination in zip(images, destinations):
        with Image.open(image_path) as image:
            probability = foreground_probability(image.convert("L"), models, device)
        mask = postprocess(probability, selection["threshold"], selection["kernel"])
        Image.fromarray(mask * 255).save(destination)
    print(f"Saved {len(images)} masks to {args.output} ({args.dataset}, round {selection['round']}).")


if __name__ == "__main__":
    main()
