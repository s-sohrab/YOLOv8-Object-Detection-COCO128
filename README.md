# YOLOv8 Object Detection – COCO128

An end-to-end object detection project using YOLOv8n and the COCO128 dataset.

This repository contains the implementation of a YOLOv8-based object detection workflow, including dataset preparation, fine-tuning, validation, evaluation, and visual prediction.

## Project Highlights

- YOLOv8n object detection
- Transfer learning using pretrained weights
- COCO128 dataset preparation
- Training and validation pipeline
- Precision, Recall, and mAP evaluation
- Bounding-box visualization
- Training and evaluation plots

## Experimental Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Dataset | COCO128 |
| Training Images | 102 |
| Validation Images | 26 |
| Epochs | 20 |
| Image Size | 640 |
| Batch Size | 8 |
| Framework | Ultralytics / PyTorch |

## Evaluation Results

| Metric | Score |
|---|---:|
| Precision | 0.7266 |
| Recall | 0.6112 |
| mAP@50 | 0.7378 |
| mAP@75 | 0.6327 |
| mAP@50–95 | 0.5830 |

## Example Predictions

The model successfully detected objects such as:

- Zebra
- Person
- Umbrella
- Motorcycle
- Skateboard

Prediction examples and evaluation plots are available in the `results/` directory.

## Installation

```bash
pip install ultralytics pyyaml opencv-python-headless
```

## Run the Notebook

Open `YOLOv8_COCO128.ipynb` in Google Colab or Jupyter Notebook.

For GPU-based training, select an available GPU runtime in Google Colab.

## Inference

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")

results = model.predict(
    source="sample_image.jpg",
    conf=0.25,
    save=True
)
```

## Project Structure

```text
YOLOv8-Object-Detection-COCO128/
├── README.md
├── YOLOv8_COCO128.ipynb
├── requirements.txt
├── results/
│   ├── metrics.json
│   ├── training_results.png
│   ├── confusion_matrix.png
│   ├── PR_curve.png
│   └── prediction_examples/
└── weights/
    └── best.pt
```

## Important Experimental Note

This experiment uses a 128-image subset of COCO, with 102 training images and 26 validation images. The reported metrics are validation results on this subset, not results on the complete COCO benchmark.

## Model and Demo

The trained model and additional project information are available on Hugging Face:

[Hugging Face Model – YOLOv8 Object Detection](https://huggingface.co/smd20/yolov8-object-detection-coco128)

## Author

**Samad Sohrab**

- Hugging Face: https://huggingface.co/smd20
- GitHub: https://github.com/s-sohrab

---

*An educational and experimental computer vision project.*
