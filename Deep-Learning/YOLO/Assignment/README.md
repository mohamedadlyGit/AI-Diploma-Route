# YOLO computer vision assignment

Four executed notebooks cover custom detection, traffic counting and viewpoint mapping. [Open the combined notebook](my_yolo.ipynb) or review the individual submissions below. The [assignment brief](Yolo.pdf) lists the questions and deliverables.

| Task | Notebook | Saved output |
|---|---|---|
| Fire and smoke | [Training and inference](mohamed_adly_fire_smoke_detection.ipynb) | [Annotated clip](runs/fire_prediction.mp4) · [Training run](runs/fire_smoke/) |
| Object counting | [Vehicle tracking](mohamed_adly_object_counting.ipynb) | [Counted traffic](runs/counted.mp4) |
| VisionEye | [Viewpoint mapping](mohamed_adly_visioneye_mapping.ipynb) | [Mapped traffic](runs/visioneye.mp4) |
| Neural Ocean | [Training and test images](mohamed_adly_neural_ocean_detection.ipynb) | [Predictions](runs/ocean_predictions/) · [Training run](runs/neural_ocean/) |

## Results

The counter recorded **11 crossings** (8 downward, 3 upward) over 538 frames. It tracks cars, motorcycles, buses and trucks across y = 432 on a 1280 × 720 frame. VisionEye connects car and truck centers to (640, 719). These outputs describe this clip only.

The table reports validation metrics from the epoch with the highest mAP50–95 for each detector. The fire run resumed after epoch 26, so the time column restarts in its CSV. Neural Ocean training was stopped manually after 54 of 60 planned epochs. Both ocean checkpoints were finalized for inference, and the best checkpoint was validated again.

| Detector | Epochs run | Peak epoch | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| [Fire and smoke](runs/fire_smoke/results.csv) | 50 | 47 | 0.646 | 0.529 | 0.569 | 0.272 |
| [Neural Ocean](runs/neural_ocean/results.csv) | 54 | 53 | 0.657 | 0.692 | 0.708 | 0.441 |

Each run contains training curves, a confusion matrix and two checkpoints. Use [fire best.pt](runs/fire_smoke/weights/best.pt) or [ocean best.pt](runs/neural_ocean/weights/best.pt) for inference. The two `last.pt` files preserve the final weights.

### Held-out ocean images

A match requires the labeled class and at least 0.50 intersection over union (IoU) at a confidence threshold of 0.25. Four cases illustrate predictions on individual objects.

| Image | Outcome |
|---|---|
| [Mask](runs/ocean_predictions/Mask.jpg) | correct · IoU: 0.65 · Extra boxes: 0 |
| [cellphone](runs/ocean_predictions/cellphone.jpg) | correct · IoU: 0.94 · Extra boxes: 0 |
| [pbag](runs/ocean_predictions/pbag.jpg) | missed at confidence 0.25 |
| [pbottle](runs/ocean_predictions/pbottle.jpg) | correct · IoU: 0.94 · Extra boxes: 0 |

## Run locally

1. Clone with Git LFS installed. Run `git lfs pull` to retrieve both original dataset archives.
2. Open this assignment directory in a Python environment with PyTorch and torchvision installed for your CPU or GPU. Run `python -m pip install -r requirements.txt`.
3. Open a notebook using that environment as the kernel, then run the cells in order. The notebooks read bundled files, reuse finished training runs and regenerate the predictions. Use the MP4 links to download videos if your browser cannot play them directly.

### Standalone training

```powershell
python train.py fire
python train.py ocean
python train.py both --project runs/retrain
```

The first two commands reuse completed runs or resume an interrupted checkpoint with optimizer state. The last command starts both models in a separate directory on first use. Set `--device cpu` to use a CPU or `--workers 0` to load data in the main process.

## Inputs and attribution

- [Fire and smoke detector v14](https://universe.roboflow.com/gfo-fc1de/fire-and-smoke-detector-yykya/dataset/14) by gfo-fc1de and [Neural Ocean v3](https://universe.roboflow.com/neural-ocean/neural_ocean/dataset/3) by Neural Ocean are supplied as the original [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) Roboflow exports. The ocean archive retains the name UnderWater in its metadata. Both archives include their original attribution files. Boxes drawn on predictions are model outputs.
- The scripts unpack the archives under `datasets/` on first use. If neither extracted data nor an archive is present, the loader uses `ROBOFLOW_API_KEY` or a private prompt to download that version from Roboflow.
- [Fire input](fire.mp4) from [salim4n/Fire_Detection](https://github.com/salim4n/Fire_Detection) and [highway input](vehicles.mp4) from [Roboflow Supervision examples](https://media.roboflow.com/supervision/video-examples/vehicles.mp4).
- [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) supplies the pretrained weights, detection training, ObjectCounter and VisionEye.
