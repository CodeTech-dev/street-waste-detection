# Street Waste Detection and classifier
An end-to-end deep learning pipeline with YOLO11 Instance Segmentation, ONNX Inference, a Streamlit App and a Dockerized API

LIVE APP URL: https://waste-detection-classifier.streamlit.app/

## 1. Project Overview
This project detects litter in a photo, labels each item by material, counts the items and shows which materials are generally recyclable. The model is a YOLO11s segmentation network trained on the TACO litter dataset. It was exported to ONNX so that the deployed app runs on CPU without PyTorch.

Key components:
- Exploratory data analysis of the annotations, classes and image sizes
- Data preparation: 60 TACO categories merged into 6 classes, converted to YOLO segmentation format
- Training and evaluation, including a class-agnostic coverage analysis
- ONNX export at 640 px and 1024 px
- A Streamlit web app, a FastAPI service and a Dockerfile for local use

The system accepts an image and returns the detected items with confidence scores, counts per class, a recycling breakdown and an annotated image.

## 2. Problem Statement
Litter on streets is usually monitored by eye, which is slow and inconsistent. The objective is to:
> Automatically detect, classify and count visible waste items in a street photo, and group them by material. This is formulated as an instance segmentation problem with 6 classes. The first design also gave a cleanup risk level based on the share of the image covered by waste. It was removed because coverage does not measure the real amount of waste (see section 6).

## 3. Dataset Description
**Dataset:** TACO (Trash Annotations in Context)
- Kaggle copy used here: https://www.kaggle.com/datasets/kneroma/tacotrashdataset
- Official source: https://github.com/pedropro/TACO
- Download instructions: [data/README.md](data/README.md)

**Image characteristics**
- File format: `.jpg`
- Image type: RGB photos of litter, mostly taken with mobile phones
- Image size: varies; most are large (for example 2448 x 3264)
- Total: 1,500 images and 4,784 annotated objects in 60 categories

**Labels**
Annotations are in COCO JSON format, with a polygon mask and bounding box per object. The 60 categories were merged into 6 classes. Cigarettes (667 objects) were dropped because they are too small to detect at street distance.


## 4. Project Structure

```
street-waste-detection/
│
├── data/
│   └── README.md              # how to get the dataset
│
├── models/
│   ├── model_640.onnx         # default deployed model
│   └── model_1024.onnx        # higher-resolution alternative
│
├── sample/                    # test images
│
├── prepare.ipynb              # data inspection, EDA, data preparation
├── train.ipynb                # training and evaluation
│
├── train.py                   # trains the model
├── predict.py                 # ONNX inference, FastAPI service, CLI
├── streamlit_app.py           # web app
├── model_info.json            # model metadata
│
├── pyproject.toml             # dependencies
├── uv.lock                    # locked versions
├── requirements.txt
│
├── Dockerfile                 # local testing and deployment
├── .dockerignore
├── .gitignore
├── .python-version
│
└── README.md
```

## 5. Exploratory Data Analysis (EDA)
EDA was done to understand the data and guide the class design.

**Key steps**
- Category and class distribution analysis
- Instances per image and images per class
- Object size relative to the image
- Sample images with masks for each class

**Files:** `prepare.ipynb` (plots are shown in the notebook outputs)

**Findings**
- The data is imbalanced: `rigid_plastic` has about 5 times as many objects as `glass`.
- Organic waste has only 8 examples, too few to learn, so it was merged into `other`.
- Many objects are very small, which led to training at 1024 px.
- The median image has 2 labelled objects; the busiest has 90.
- TACO is close-up photography, which differs from street-camera footage.

## 6. Model Development & Training
The data was split by image into 70% train, 15% validation and 15% test (seed 42), after removing images that had only cigarette labels.

### Convolutional Neural Networks (YOLO11s-seg)
Common setup:

- Pretrained `yolo11s-seg` weights
- Image size 1024, batch size 8, one T4 GPU
- Ultralytics default losses and augmentation, cosine learning rate

One architecture was trained. The runs below are a pipeline check, the full training run and the deployment exports.

### Run 2: Full training (up to 100 epochs)

**Settings:** 100 epochs, early-stopping patience 25, mosaic off for the last 10 epochs.
- Best mask mAP50: 0.255 at epoch 85
- Training losses kept falling while validation losses flattened after about epoch 50

**Conclusion:** mild overfitting. More varied data is likely to help more than more epochs.

Validation results per class (masks):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| rigid_plastic | 0.532 | 0.469 | 0.424 | 0.297 |
| plastic_bags_films | 0.461 | 0.274 | 0.271 | 0.183 |
| metal | 0.416 | 0.350 | 0.319 | 0.240 |
| glass | 0.234 | 0.048 | 0.063 | 0.046 |
| paper_cardboard | 0.489 | 0.467 | 0.335 | 0.233 |
| other | 0.263 | 0.075 | 0.114 | 0.067 |

Most errors are missed objects, not confusion between classes. In the confusion matrix, 62% of glass objects were missed.


### Coverage analysis (why the risk level was removed)
With all masks merged into one "waste" area, the PyTorch model scored as follows on the test set at confidence 0.30:

| Measure | Result |
|---|---|
| Mean IoU | 0.652 |
| Area recall | 0.775 |
| Area precision | 0.797 |
| Coverage correlation (Spearman) | 0.734 |

The average looked good, but only 3 of 8 heavily littered images were rated High. Missed and overlapping items make covered area a poor measure of how much waste there is, so the risk level was dropped.

### Model Comparison Summary

| Model | Split | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|
| YOLO11s-seg, 3 epochs | Validation | 0.129 | 0.087 |
| YOLO11s-seg, full training | Validation | 0.254 | 0.178 |
| YOLO11s-seg, full training | Test | 0.259 | not recorded |

#### Final Model Selection
**Selected model:** YOLO11s-seg, best checkpoint from the full run.

#### Saved Model
`models/model_640.onnx` (default) and `models/model_1024.onnx`

## 7. Training Execution
A GPU is needed. First prepare the dataset with `prepare.ipynb`.

**Option A: Notebook** (`train.ipynb`)

**Option B: Script**

```bash
uv sync --group train
uv run --group train python train.py --data path/to/data.yaml --export models/model.pt
```
Then export to ONNX:
```bash
uv run --group train yolo export model=models/model.pt format=onnx imgsz=640 simplify=True
```

The export is written next to the weights; rename it to `model_640.onnx`. Repeat with `imgsz=1024` for the larger model.
Training-only dependencies (PyTorch, Ultralytics, ONNX) are in the `train` group of `pyproject.toml`.

## 8. Inference Pipeline
`predict.py` runs the ONNX model with ONNX Runtime. It powers the Streamlit app, a FastAPI REST API and a command line tool.

**Endpoints**

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Analyse an image |
| GET | `/health` | Status, classes and settings |
| GET | `/materials` | Recycling groups and notes |


**Output** (example):

```json
{
  "counts": {"rigid_plastic": 1, "plastic_bags_films": 1, "metal": 0,
             "glass": 0, "paper_cardboard": 0, "other": 0},
  "total_items": 2,
  "detections": [
    {"class_name": "plastic_bags_films", "confidence": 0.61,
     "bbox": [253, 399, 354, 488], "group": "hard_to_recycle"},
    {"class_name": "rigid_plastic", "confidence": 0.38,
     "bbox": [151, 250, 168, 262], "group": "recyclable"}
  ],
  "recycling": {"recyclable": 1, "hard_to_recycle": 1, "unsure": 0},
  "annotated_jpeg_base64": null
}
```

**Settings** (environment variables)

| Variable | Default |
|---|---|
| `WASTE_WEIGHTS` | `models/model_640.onnx` |
| `WASTE_CONF` | `0.25` |
| `WASTE_MAX_DET` | `100` |
| `WASTE_MAX_UPLOAD_MB` | `10` |

## 9. Clone Repository
```bash
git clone https://github.com/CodeTech-dev/street-waste-detection.git
cd street-waste-detection
```

## 10. Run with Docker
Build the image:

```bash
docker build -t waste-detection .
```

Run the container:

```bash
docker run -it --rm -p 8000:8000 waste-detection
```

To use the 1024 px model:

```bash
docker run --rm -p 8000:8000 -e WASTE_WEIGHTS=/app/models/model_1024.onnx street-waste
```

## Test the API

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample/IMAGE_NAME.jpg"
```
The response has the format shown in section 8.

## 10. Cloud Deployment (Streamlit Community Cloud)
The web app is deployed on Streamlit Community Cloud, which runs `streamlit_app.py` straight from this GitHub repository. The app sleeps after a period without visitors, so the first visit may take longer.

**Live app:** <https://waste-detection-classifier.streamlit.app/>

## 11. Conclusion
This project takes a litter dataset through EDA, preparation, training, evaluation, ONNX export and deployment. The model is most useful on clear photos where items are separate and not too small. Its main limitations are:

- **Modest accuracy:** test mask mAP50 is 0.259.
- **Weak classes:** glass and `other` are often missed.
- **Organic waste** is not a class of its own.
- **Piles are undercounted** because items overlap.
- **Domain gap:** it was trained on close-up photos and has not been validated on street cameras.
- **Recycling advice is generic:** it is based on material, and local rules differ.


## Acknowledgements
TACO: Proença, P. F. and Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.* https://arxiv.org/abs/2003.06975
