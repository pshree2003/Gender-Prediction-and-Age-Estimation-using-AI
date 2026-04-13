# Gender Prediction & Age Estimation using AI

This project predicts a person's gender and estimates age from facial images using a shared deep learning model.

It is designed as a practical AI project with:

- A multitask CNN built with PyTorch
- Face-aware image preprocessing using OpenCV Haar cascades
- Training code for custom datasets
- CLI inference for single images
- A Streamlit demo for interactive predictions

## What it solves

The system analyzes visual data and learns patterns from facial appearance to estimate:

- `gender`: binary classification
- `age`: regression output in years

This kind of model can be used in marketing analytics, security workflows, customer insights, and personalized product experiences.

## Project Structure

- `src/gender_age_ai/model.py` - multitask neural network
- `src/gender_age_ai/data.py` - dataset and preprocessing helpers
- `src/gender_age_ai/train.py` - training entry point
- `src/gender_age_ai/predict.py` - single-image inference CLI
- `src/gender_age_ai/app_streamlit.py` - interactive demo app
- `src/gender_age_ai/utils.py` - face detection and image utilities

## Dataset Format

Prepare a CSV file with these columns:

- `image_path`: relative or absolute path to the face image
- `age`: age in years
- `gender`: `0` for female, `1` for male

Example:

```csv
image_path,age,gender
data/images/001.jpg,24,1
data/images/002.jpg,31,0
```

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train

```bash
python -m src.gender_age_ai.train --csv data/labels.csv --image-root . --output-dir artifacts --epochs 10
```

## Predict on an Image

```bash
python -m src.gender_age_ai.predict --checkpoint artifacts/gender_age_model.pt --image samples/person.jpg
```

## Run the Demo App

```bash
streamlit run src/gender_age_ai/app_streamlit.py
```

## Notes

- The training code is ready for real datasets such as UTKFace or a custom labeled face dataset.
- If you have a GPU, PyTorch will use it automatically.
- The project currently focuses on visual input. Audio-based age and gender estimation can be added later with a separate speech model pipeline.
