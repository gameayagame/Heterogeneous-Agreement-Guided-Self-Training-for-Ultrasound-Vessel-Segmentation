# Heterogeneous Agreement-Guided Semi-Supervised Ultrasound Segmentation

This package contains the two segmentation networks and the trained A/B checkpoint pairs for the final manuscript's main comparison with 10% labeled training data. Model A uses an EfficientNet-B0 encoder and a U-Net decoder. Model B is a lightweight PIDNet-inspired network with parallel context and detail pathways.

| Dataset | `--dataset` | Selected round | Threshold | Closing kernel |
| --- | --- | ---: | ---: | ---: |
| Radial Artery (RA), 10% labeled | `ra` | 3 | 0.48 | 0 |
| Carotid | `carotid` | 3 | 0.45 | 5 |
| CAMUS | `camus` | 2 | 0.48 | 7 |
| Ultrasound Nerve | `ultrasound_nerve` | 2 | 0.45 | 0 |

Round selection uses the mean of the best validation IoUs of models A and B across the initialization stage and the first three self-training rounds. Inference settings are in [checkpoints.json](checkpoints.json). The corresponding checkpoint pair is in `weights/<dataset>/`.

## Inference

Use Python 3.10 and install the dependencies. For GPU inference, use a PyTorch build and NVIDIA driver compatible with your CUDA environment.

```bash
python -m pip install -r requirements.txt
python predict.py --dataset ra --input path/to/images --output predictions/ra
```

`--input` accepts an image or a folder. Output masks are 8-bit PNGs at the original image size (0 for background and 255 for foreground). Use `--device cpu` or `--device cuda:0` to select a device. `--weights-dir` accepts a relocated checkpoint root. The default checkpoint root is resolved relative to the script.

The predictor averages foreground probabilities from both networks at 224, 256, and 288 pixels with original, horizontal-flip, and vertical-flip views. It applies the validation-selected threshold, connected-component filtering, and morphological closing. Inference requires only the image and the A/B checkpoint pair.

Use CUDA to reproduce the reported evaluation. CPU and GPU arithmetic can produce small probability differences at the foreground threshold.

## GitHub weights

The included `.gitattributes` configures Git LFS for the checkpoint files. With Git LFS installed, run `git lfs install` in your local repository before adding the files to Git. After cloning the published repository, run `git lfs pull` to fetch the checkpoint files if needed.
