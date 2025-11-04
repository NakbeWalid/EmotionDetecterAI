# EmotionDetecterAI
MoodCam: Emotion Detection via Machine Learning

A computer vision project, created during a hackathon, capable of detecting and identifying human emotions in real-time from a video stream.

Objective

The objective of this project was to develop, train, and deploy a Machine Learning model using TensorFlow and Keras to classify emotions (e.g., joy, sadness, anger, surprise) captured from a webcam.

Technologies Used

Python: The primary language for the project.

TensorFlow / Keras: For creating, training, and evaluating the convolutional neural network (CNN) model.

OpenCV: For webcam video capture, face detection (Haar Cascades or similar), and image preprocessing.

Numpy: For manipulating image arrays.

Jupyter Notebook (.ipynb): For exploration, prototyping, and model training.

Project Structure

Here is a description of the key files in this repository:

.
├── 📄 .gitignore           # File to ignore datasets and models

├── 🐍 evaluate.py         # Script to evaluate model performance

├── 📓 moodcam.ipynb       # Exploratory or test notebook

├── 🐍 moodcam_app.py      # Main application that launches the webcam

├── 📓 moodcam_training.ipynb # Main notebook for model training

├── 📄 requirements.txt     # Python dependency list (formerly 'requirements')

├── 🐍 train_mobilenet.py  # Training script (alternative to the notebook)

│
├── 📁 dataset/             # (Ignored by Git) Contains training/validation images

└── 📁 outputs/             # (Ignored by Git) Contains saved models (.h5, .pb)


Installation

To run this project locally, follow these steps:

Clone the repository:

git clone [YOUR_GITHUB_URL_HERE]
cd [PROJECT_FOLDER_NAME]


Create a virtual environment (recommended):

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install dependencies:
(Ensure your 'requirements' file is renamed to 'requirements.txt')

pip install -r requirements.txt


Obtain the dataset:
This repository does not include the data. You will need to download an emotion detection dataset (like FER2013, CK+, etc.) and place it in a dataset/ folder, structured as expected by the training scripts.

Usage

There are two main usage modes:

1. Train the Model

To train your own model, open and run the moodcam_training.ipynb notebook. Ensure your dataset is correctly placed in the dataset/ folder.

jupyter notebook moodcam_training.ipynb


or run the script:

python train_mobilenet.py


2. Run the Application

Once you have a trained model (saved in the outputs/ folder), you can run the main real-time detection application:

python moodcam_app.py


The application will open your webcam, detect your face, and display the predicted emotion on the screen.

Important Notes

Dataset: The dataset is not included in this repository due to its size.

Pre-trained Models: Model files (.h5, .pb, etc.) generated in the outputs/ folder are also ignored by Git. You must train the model yourself by following the steps above for the moodcam_app.py application to work.
