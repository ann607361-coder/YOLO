# YOLO Computer Vision Project

A practical computer vision project built with **YOLOv8** and
**OpenCV**. It explores object detection, object counting, visual
tracking, and custom model training through four independent workflows.

## Project Overview

  -----------------------------------------------------------------------
  Module                  Objective               Main Tools
  ----------------------- ----------------------- -----------------------
  Fire & Smoke Detection  Train a custom model to YOLOv8, Roboflow
                          detect fire and smoke,  dataset, OpenCV
                          then evaluate it on     
                          images and a video      

  Object Counting         Detect, track, and      YOLOv8,
                          count selected objects  `ObjectCounter`, OpenCV
                          crossing a defined      
                          region in a video       

  VisionEye Mapping       Visualize detected      YOLOv8, `VisionEye`,
                          objects in a video      OpenCV
                          using the VisionEye     
                          solution                

  Neural Ocean Detection  Train a custom          YOLOv8, Roboflow
                          object-detection model  dataset
                          and test it on unseen   
                          images                  
  -----------------------------------------------------------------------

## Technology Stack

-   Python
-   Ultralytics YOLOv8
-   PyTorch
-   OpenCV
-   NumPy
-   Matplotlib
-   Jupyter Notebook

## Repository Structure

``` text
YOLO/
├── fire_smoke_detection.ipynb
├── object_counting.ipynb
├── visioneye_mapping.ipynb
├── neural_ocean_detection.ipynb
├── yolov8n.pt
├── datasets/
│   ├── fire_smoke/
│   └── neural_ocean/
├── videos/
│   ├── fire_smoke.mp4
│   └── traffic.mp4
├── test_images/
├── outputs/
└── submission_models/
```

The folder names above describe the intended organization. Dataset
archives may contain an additional nested folder after extraction; each
dataset must include its `data.yaml` file and the corresponding
image/label folders.

## Setup

1.  Create and activate a Python environment.

2.  Install the required libraries:

    ``` bash
    python -m pip install ultralytics opencv-python matplotlib pyyaml
    ```

    Install PyTorch separately if it is not already available in the
    environment, using a build compatible with the installed Python
    version and hardware.

3.  Place the pretrained `yolov8n.pt` file in the project root, beside
    the notebooks.

4.  Download and extract both datasets into the `datasets/` directory.

5.  Place the test videos in `videos/`.

6.  Place unseen test images for the Neural Ocean model in
    `test_images/`.

7.  Open the notebooks in VS Code or Jupyter and run the relevant
    notebook from top to bottom.

**Dataset access:** The datasets are downloaded manually from Roboflow
Universe. No Roboflow API key is required by these workflows.

## Datasets and Test Resources

### Fire & Smoke Detection

-   Roboflow project: [Fire and Smoke
    Detector](https://universe.roboflow.com/gfo-fc1de/fire-and-smoke-detector-yykya/dataset/14)
-   Version: 14
-   Format: YOLO
-   Test video source: [Pexels Fire and Smoke
    Videos](https://www.pexels.com/search/videos/fire%20and%20smoke/)

### Neural Ocean Detection

-   Roboflow project: [Neural
    Ocean](https://universe.roboflow.com/neural-ocean/neural_ocean/dataset/3)
-   Version: 3
-   Format: YOLO
-   Additional unseen images: [Google Drive Test
    Images](https://drive.google.com/drive/folders/1niy-KRL_1TD1ly0DLOn4DmzBa18wxRsu?usp=sharing)

### Object Counting and VisionEye

-   Video source: [Pexels Traffic
    Videos](https://www.pexels.com/search/videos/traffic/)
-   The same suitable traffic video can be used by both modules.

Use videos and images that are appropriate for the selected classes and
ensure that you have permission to use them.

## Workflow Details

### 1. Fire & Smoke Detection

-   Load the Fire & Smoke dataset configuration from `data.yaml`.
-   Inspect the dataset structure and class names.
-   Fine-tune a YOLOv8 nano model for approximately 50 epochs at an
    image size of 640.
-   Review the training results, validation metrics, confusion matrix,
    and saved model weights when available.
-   Run inference on the test video and save the annotated output.

### 2. Object Counting

-   Inspect the input video's frame size and frame rate.
-   Define a counting line using coordinates obtained from
    [PolygonZone](https://polygonzone.roboflow.com/).
-   Detect and track selected object classes.
-   Count objects crossing the defined region and export the processed
    video.

### 3. VisionEye Mapping

-   Load a pretrained YOLOv8 model.
-   Select the object classes to visualize.
-   Process the video frame by frame using the VisionEye solution.
-   Save the resulting annotated video.

### 4. Neural Ocean Detection

-   Load the Neural Ocean dataset configuration from `data.yaml`.
-   Fine-tune a YOLOv8 nano model for approximately 60 epochs, using an
    image size of up to 832 where hardware resources allow.
-   Monitor validation performance and retain the best and last
    checkpoints.
-   Run predictions on multiple unseen images.
-   Review the predictions, confidence values, and missed or incorrect
    detections.

## Expected Outputs

Depending on the workflow, generated files include:

-   Training logs and metric plots.
-   Validation results and confusion matrices, when generated by the
    training run.
-   Annotated fire/smoke and traffic videos.
-   Object-counting results, including incoming and outgoing counts.
-   VisionEye annotated video.
-   Prediction images for unseen Neural Ocean samples.
-   Trained model checkpoints, including `best.pt` and `last.pt`.

The notebooks save outputs under their configured `runs/`, `outputs/`,
and `submission_models/` directories. Actual metrics, counts, and
observations should be recorded after running the notebooks; they are
not fixed in advance.

## Hardware Notes

-   A CUDA-enabled GPU can reduce training time. The notebooks can
    select CPU when CUDA is unavailable.
-   Training on a GPU with limited VRAM may require a smaller batch size
    or image size.
-   For the Neural Ocean model, reduce the image size from 832 to 640 if
    GPU memory is insufficient.
-   Keep the original datasets, trained weights, and generated videos
    organized; these files can be large.

## Notes

-   Run each notebook from the project root so relative paths resolve as
    expected.
-   Keep `yolov8n.pt` in the project root, or update the model path in
    the notebooks.
-   Do not commit large datasets, videos, virtual environments, or cache
    folders to GitHub unless repository size and usage rights permit it.
-   Replace `` in notebook filenames with the appropriate
    name before publishing.
