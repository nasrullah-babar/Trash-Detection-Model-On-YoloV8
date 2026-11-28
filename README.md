<p align="center">
  <img src="assets/banner.jpg" alt="Environmental Waste Classification Banner" width="100%" />
</p>

<h1 align="center">Environmental Waste Classification Model (YOLOv8)</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/NVIDIA_Jetson_Nano-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

---

## Table of Contents
* [Overview](#overview)
* [Key Features & Tech Stack](#key-features--tech-stack)
* [System Architecture & Visuals](#system-architecture--visuals)
* [Repository Structure](#repository-structure)
* [Installation & Usage](#installation--usage)
* [Outcome & Reflections](#outcome--reflections)
* [Next Steps & Getting Involved](#next-steps--getting-involved)
* [Conclusion](#conclusion)
* [License & Citations](#license--citations)

---

## Overview
A lot of recyclable waste ends up in landfills simply because people toss items into the wrong bin. Even a few misplaced items can contaminate an entire batch. I built this project to see if a lightweight computer vision model could spot and classify trash in real time, with the long-term goal of running it inside a smart recycling bin.

Rather than relying on heavy cloud servers, the whole setup is designed to run on small, low-power hardware like an **NVIDIA Jetson Nano**.

**How the pipeline works:**
1. **Data Conversion:** I start with the public TACO (Trash Annotations in Context) dataset and convert its COCO JSON labels into the text format YOLOv8 expects.
2. **Dataset Splitting:** A custom script splits the images and labels into separate training and validation folders so I can test the model fairly.
3. **Model Training:** I fine-tune a compact YOLOv8-Small (`yolov8s.pt`) model to recognize 60+ types of litter in messy, real-world backgrounds.
4. **Live & Recorded Detection:** Once trained, the model runs on either a live webcam feed or a recorded video, drawing labeled bounding boxes around waste as it appears.

---

## Key Features & Tech Stack
* **60+ Waste Categories:** Trained on TACO to tell apart plastic bottles, cans, wrappers, paper, glass, and other common litter.
* **Live and Video Modes:** Works with a live camera (`LiveFeed.py`) or saved video clips (`recordedfeed.py`).
* **Custom Preprocessing Scripts:** Handles JSON-to-YOLO conversion and train/validation splitting automatically.
* **Edge-Friendly Size:** Uses `yolov8s` so it stays fast enough for an NVIDIA Jetson Nano without eating up too much memory.

**Tools & Technologies:**
* **Language:** Python 3
* **ML & Computer Vision:** Ultralytics YOLOv8, PyTorch, OpenCV
* **Dataset:** TACO (Trash Annotations in Context)
* **Hardware Target:** NVIDIA Jetson Nano

---

## System Architecture & Visuals

### End-to-End Pipeline
<p align="center">
  <img src="assets/architecture.jpg" alt="Waste Classification Pipeline Diagram" width="100%" />
</p>

*Figure 1: Overview of the five-stage workflow, moving from raw TACO dataset files to live edge inference on a Jetson Nano.*

### Training Results & Detection Samples
<p align="center">
  <img src="runs/detect/train/train_batch0.jpg" alt="YOLOv8 Training and Validation Metrics" width="85%" />
</p>

*Figure 2: Training and validation loss curves alongside precision, recall, and mAP over the course of training.*

<p align="center">
  <img src="runs/detect/train/labels.jpg" alt="Sample Waste Detection Output" width="85%" />
</p>

*Figure 3: Sample predictions from the validation set showing bounding boxes and confidence scores on real-world trash.*

---

## Repository Structure
```text
├── conv_json.py        # Converts TACO COCO JSON annotations to YOLO .txt files
├── DatasetPlit.py      # Splits images and labels into train and val folders
├── taco_yolov8.yaml    # Dataset config file (folder paths and class names)
├── train.py            # Runs YOLOv8s fine-tuning on the TACO dataset
├── test.py             # Tests the trained model on sample images
├── LiveFeed.py         # Runs real-time detection from a webcam
├── recordedfeed.py     # Runs detection on pre-recorded video files
├── yolov8s.pt          # Base YOLOv8-Small pretrained weights
└── runs/detect/train/  # Saved training logs, metrics charts, and validation outputs
```

## Installation & Usage

### 1. Prerequisites
You will need Python 3.8 or newer. A CUDA-enabled GPU helps a lot during training, though you can run inference on a CPU or an NVIDIA Jetson Nano.

### 2. Clone the Repo & Install Packages
```bash
git clone [https://github.com/nasrullah-babar/Trash-Detection-Model-On-YoloV8.git](https://github.com/nasrullah-babar/Trash-Detection-Model-On-YoloV8.git)
cd Trash-Detection-Model-On-YoloV8
pip install ultralytics opencv-python torch torchvision
```

### 3. Set Up the TACO Dataset
1. Download the [TACO Dataset](http://tacodataset.org/) and put the images and `annotations.json` in your working folder.
2. Run the preprocessing scripts to format the labels and split the data:
```bash
python conv_json.py
python DatasetPlit.py
```
3. Open `taco_yolov8.yaml` and update the directory paths to match where you saved the dataset.

### 4. Train or Run Detection
* **Train the model:**
```bash
python train.py
```
* **Run live webcam detection:**
```bash
python LiveFeed.py
```
* **Run detection on a video file:**
```bash
python recordedfeed.py
```

---

## Outcome & Reflections
Working on this from scratch taught me a few practical things about computer vision that you do not really run into until you try deploying a model yourself:

* **Speed vs. Accuracy (`yolov8s`):** Bigger models like `yolov8l` or `yolov8x` pick up slightly more detail, but they are way too heavy for a Jetson Nano. Going with `yolov8s.pt` gave me a solid middle ground where frame rates stay usable while still hitting strong detection accuracy.
* **Messy Annotations & Class Imbalance:** TACO uses nested COCO JSON files, and some classes (like plastic bottles and cigarette butts) show up way more often than others. Writing `conv_json.py` and `DatasetPlit.py` myself made it much easier to catch bounding-box normalization bugs early before wasting GPU time on bad training runs.
* **Real-World Lighting:** Real trash is rarely clean or sitting on a plain background. Testing on my webcam with `LiveFeed.py` showed that I had to tweak the confidence threshold carefully so the model would stop flagging random background objects in dim lighting.

---

## Next Steps & Getting Involved
Here is what I plan to work on next as I keep building this out:
* **TensorRT Export:** Converting the weights to TensorRT FP16 to squeeze more FPS out of the Jetson Nano.
* **Simpler Bin Categories:** Grouping the 60+ specific TACO labels into 4 or 5 practical bin types (Plastic, Metal, Paper, Glass, Landfill) to make physical sorting more reliable.
* **Servo Integration:** Hooking the detection output up to a basic motorized lid or chute prototype.

If you have ideas, spot a bug, or want to build on this, feel free to open an issue or reach out:
* **LinkedIn:** [linkedin.com/in/nasrullah-babar-mufti](https://www.linkedin.com/in/nasrullah-babar-mufti)
* **Email:** nmuft@uic.edu

---

## Conclusion
Thanks for taking a look at this project. Taking a model all the way from raw JSON parsing to real-time detection on edge hardware was a fun challenge, and it gave me a much better feel for what it takes to get machine learning working outside of a notebook.

---

## License & Citations
* **License:** Released under the [MIT License](LICENSE).
* **Dataset:** Proença, P. F., & Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection*. [tacodataset.org](http://tacodataset.org/)
* **Framework:** Ultralytics YOLOv8 ([github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics))
