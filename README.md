# AI Deepfake Detection Using Deep Learning

## Overview

This project detects whether a video is **real or manipulated** by analyzing facial information across its frames. It combines visual feature extraction with temporal sequence modeling to learn both frame-level details and changes over time.

The pipeline extracts faces from video frames, processes them with a deep learning model, and predicts whether the video is real or fake.

## How It Works

1. **Video input:** A video is provided for analysis.
2. **Face extraction:** MediaPipe is used to locate and extract faces from selected frames.
3. **Visual feature extraction:** A pretrained ResNet50 network extracts facial features from each frame.
4. **Temporal analysis:** A multi-layer bidirectional LSTM learns relationships between frame features over time.
5. **Attention:** A multi-head attention layer helps the model focus on useful information in the sequence.
6. **Classification:** The final classifier predicts whether the video is real or manipulated.

## Model Architecture

The detection model combines:

- **ResNet50** — extracts visual features from face frames.
- **Bidirectional LSTM** — models temporal relationships in the video sequence.
- **Multi-head attention** — learns which sequence information is useful for classification.
- **Classification head** — produces the real/fake prediction.

The project also includes a training pipeline with data augmentation and validation-based model selection.

## Training

The training workflow includes:

- Training with binary classification loss
- AdamW optimization and cosine learning-rate scheduling
- Mixed-precision training to reduce memory usage
- Gradient clipping for training stability
- Early stopping and validation checkpoints
- Evaluation using accuracy, precision, recall, F1-score, and ROC-AUC

The model is also fine-tuned using an additional set of real and fake videos. Dataset splits and evaluation results should be reported based on the actual experiment configuration.

## Features

- Video-based real/fake classification
- Face extraction using MediaPipe
- Spatial feature learning with ResNet50
- Temporal modeling with bidirectional LSTM
- Attention-based sequence representation
- Training and validation workflow
- Inference on an individual video

## Technologies Used

- Python
- PyTorch
- ResNet50
- LSTM
- Attention mechanism
- MediaPipe
- OpenCV
- NumPy
- scikit-learn

## Project Structure

The repository contains the model notebook and supporting code for training and inference. Exact filenames and paths may vary depending on the version of the project.

## Running the Project

1. Clone or download the repository.
2. Install the required Python packages.
3. Open the project notebook in Jupyter Notebook or Google Colab.
4. Configure the dataset and model paths for your environment.
5. Run the notebook cells in order to prepare the data, train or load the model, evaluate it, and run video inference.

**Note:** Dataset paths, checkpoint locations, and package versions may need to be adjusted for your setup.

## Limitations

Predictions depend on the training data and the quality of the input video. Performance on unseen manipulation methods, low-resolution videos, or videos with obstructed faces may differ from validation results. This project is intended for experimentation and learning, not as a definitive forensic verification system.

## Future Improvements

- Evaluate on additional datasets and unseen manipulation methods
- Compare performance across different video compression levels
- Improve inference speed and memory efficiency
- Add a simple interface for uploading and analyzing videos
- Include explainability outputs to help inspect model predictions

## Disclaimer

This project is for educational and research purposes. A model prediction should not be treated as conclusive proof that a video is authentic or manipulated.
