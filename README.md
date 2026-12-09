
# Rock Paper Scissors AI

## Project Overview

This project implements a deep learning system for automatic hand gesture recognition. The application classifies uploaded images into three categories:

- Rock
- Paper
- Scissors

The project explores custom Convolutional Neural Networks (CNNs), transfer learning, fine-tuning, and web application deployment.

## Live Application

https://rock-paper-scis-sors-ai.streamlit.app

The application is deployed on Streamlit Community Cloud and allows users to upload images and receive predictions in real time.

## Project Objectives

- Develop a custom CNN for image classification.
- Improve performance using transfer learning.
- Compare different deep learning architectures.
- Evaluate model accuracy and generalization.
- Deploy the trained model as a web application.

## Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit
- Google Colab
- GitHub

## Datasets

### Original Dataset

TensorFlow Rock Paper Scissors dataset.

- Training images: 2,520 before validation split
- Testing images: 372
- Classes: Rock, Paper, Scissors

Source:
https://www.tensorflow.org/datasets/catalog/rock_paper_scissors

### Additional Dataset

Kaggle Rock Paper Scissors image dataset.

- Total images: 2,188
- Training images: 1,531
- Validation images: 328
- Testing images: 329

Source:
https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors

## Image Preprocessing

- Image resizing to 224 x 224 pixels
- RGB color conversion
- Pixel normalization to the range [0, 1]
- Random horizontal flipping
- Random rotation
- Random zoom
- Random contrast adjustment

## Model Architecture

The final model uses MobileNetV2 with pretrained ImageNet weights and a custom classification head.

Main components:

- Input layer: 224 x 224 x 3
- Data augmentation
- Input rescaling
- MobileNetV2 feature extractor
- Global Average Pooling
- Dense layer with 128 neurons
- Dropout
- Softmax output layer with 3 classes

Total model parameters: 2,422,339.

## Experimental Results

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| Initial Custom CNN | 70.43% | 0.7449 |
| Improved Custom CNN | 84.14% | 0.4307 |
| MobileNetV2 Baseline | 87.10% | 0.3676 |
| Fine-tuned MobileNetV2 | 92.47% | 0.1372 |
| Final Model - Original Dataset | 89.78% | 0.3046 |
| Final Model - Additional Dataset | 100.00% | 0.0013 |

The first four experiments were evaluated on the original test dataset.

The final model was further fine-tuned using the additional dataset to improve recognition of real hand gesture images.

## Final Model Performance

### Original Test Dataset

- Accuracy: 89.78%
- Correct predictions: 334 out of 372
- Macro F1-score: approximately 0.8973

### Additional Test Dataset

- Accuracy: 100%
- Correct predictions: 329 out of 329
- Test loss: 0.0013

These results describe performance on the specific test datasets and do not guarantee perfect accuracy on unseen real-world images.

## Web Application Features

- Image upload
- Automatic image preprocessing
- Hand gesture classification
- Prediction confidence
- Class probability visualization
- Model performance information
- JPG, JPEG and PNG support

## Repository Structure

    Rock-Paper-Scissors-AI/
    ├── app.py
    ├── requirements.txt
    ├── model_config.json
    ├── rock_paper_scissors_final.keras
    └── README.md

## Installation and Local Execution

Clone the repository:

    git clone https://github.com/Gurdiansdak/Rock-Paper-Scissors-AI.git

Navigate to the project directory:

    cd Rock-Paper-Scissors-AI

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

The deployed application uses Python 3.14 and TensorFlow 2.22.0.

## Application Testing

| Test Case | Observed Result |
|---|---|
| Rock gesture | Correct classification |
| Paper gesture | Correct classification |
| Scissors gesture | Correct classification |
| PDF upload | Unsupported file type |
| No image uploaded | No prediction performed |
| Unrelated image | Assigned to one of the three classes |

## Limitations

- The model supports only three predefined classes.
- Unrelated images may receive incorrect predictions.
- Prediction confidence does not guarantee correctness.
- Lighting, background and hand position may affect accuracy.
- Perfect accuracy on the additional test dataset may not generalize to unfamiliar images.

## Future Improvements

- Add an unknown gesture class.
- Improve out-of-distribution detection.
- Collect more diverse real-world images.
- Add webcam-based gesture recognition.
- Improve robustness under different lighting conditions.

## Conclusion

The project demonstrates the complete deep learning workflow, including dataset preparation, CNN development, transfer learning, fine-tuning, model evaluation and web deployment.

The final MobileNetV2 model achieved strong results on both test datasets and was successfully deployed as an interactive Streamlit application.

## Author

Belek Alisherov

Student ID: 55879

Course: Deep Learning

Academic Year: 2026/2027

## Disclaimer

This application was developed for educational and academic purposes.
