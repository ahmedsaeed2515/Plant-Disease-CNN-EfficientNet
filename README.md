# Nabatech Vision Pipeline 🌿

> **Overview:**
> A production-ready Computer Vision pipeline for diagnosing plant diseases using EfficientNetB4. Features automated data engineering, Colab SSD optimization, and tf.data pipelines. Part of the Nabatech Agricultural AI System.

## Architecture & Tech Stack

- **Model:** EfficientNetB4 (input size 380x380)
- **Framework:** TensorFlow / Keras
- **Data Strategy:** Transfer Learning (3-Phase Fine-tuning)

## The Data Pipeline

The pipeline addresses I/O bottlenecks by storing images in zipped archives and leveraging a local SSD (e.g. Colab) with `tf.data` for fast decompression and streaming.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/Nabatech-Vision-Pipeline.git
   cd Nabatech-Vision-Pipeline
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute the data pipeline scripts:
   ```bash
   python data_pipeline/01_nabatech_pipeline_v2.py
   python data_pipeline/02_training_kickoff.py
   ```
4. Train the model:
   ```bash
   python src/train.py
   ```
5. Evaluate or run inference as needed:
   ```bash
   python src/evaluate.py
   python src/inference.py
   ```

## Results & Metrics

*(Placeholder for accuracy plots, confusion matrix, Grad-CAM visualizations after training.)*
