# FocusFlow AI

## AI-Powered Study Activity Monitoring and Analytics System

FocusFlow AI is a webcam-based study activity monitoring
system designed to help students understand their study
activity patterns through computer vision and analytics.

## Features

- Real-time webcam monitoring
- Facial landmark detection
- Head pose estimation
- Eye closure monitoring
- Active and looking-away detection
- Away-from-desk detection
- Possible drowsiness detection
- Study session duration tracking
- Activity percentage analysis
- Study session reports
- Dataset-based ANN classification

## Technologies Used

- Python
- Flask
- TensorFlow
- Keras
- Artificial Neural Networks (ANN)
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- HTML, CSS and JavaScript

## ANN Architecture

- Input Layer: 46 processed features
- Hidden Layer 1: 64 neurons with ReLU
- Dropout: 30%
- Hidden Layer 2: 32 neurons with ReLU
- Dropout: 20%
- Output Layer: 1 neuron with Sigmoid
- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Total Trainable Parameters: 5,121

The trained ANN performs dataset-based binary classification.
Live webcam activity classification uses computer vision
and rule-based logic.

## Installation

Clone the repository and open the project directory.

Create a virtual environment:

    python -m venv .venv

Activate the virtual environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

Required model assets must be available in the project folder.

## Run the Application

    python app.py

Open the browser and visit:

    http://localhost:5000

## Test the ANN Model

    python test_model.py

## Project Structure

    FocusFlowAI/
    |-- app.py
    |-- ann_model_arch.py
    |-- focusflow_model.keras
    |-- focusflow_preprocessor.joblib
    |-- attention_detection_dataset_v3.csv
    |-- face_landmarker.task
    |-- haarcascade_frontalface_default.xml
    |-- templates/
    |   |-- index.html
    |-- test_model.py
    |-- test_landmarker.py
    |-- test_tracking.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

## Limitations

The system estimates observable study activity and does
not directly measure mental concentration.

## Future Enhancements

- Live ANN integration
- Improved activity classification
- Personalized study recommendations
- Enhanced study analytics

## Author

Kavya S A

Computer Science and Engineering

GitHub: https://github.com/AlakanurKavya
