Dog Breed Classification with MobileNetV2 & Gradio

A deep learning–based dog breed classification system that predicts the breed of a dog from an uploaded image.
The project uses transfer learning with MobileNetV2 and provides an interactive Gradio web interface for real-time predictions.

🚀 Features
Transfer learning using MobileNetV2 (ImageNet weights)
Classification of 5 dog breeds
Stratified train / validation / test split
Early stopping to prevent overfitting
Gradio UI for image upload and prediction
Clean and modular code structure

🧠 Dog Breeds Supported
Scottish Deerhound
Maltese Dog
Afghan Hound
Entlebucher
Bernese Mountain Dog

🏗️ Model Architecture
Base Model: MobileNetV2 (frozen)
Pooling: GlobalAveragePooling2D
Dense Layer: 128 neurons (ReLU)
Regularization: Dropout (0.5)
Output: Softmax classifier

📂 Project Structure
Dog Breed Classification/
│── app.py                  # Gradio inference app
│── data.ipynb              # Data preparation & training notebook
│── labels.csv              # Image labels
│── requirements.txt        # Dependencies
│── .gitignore              # Ignored files


Dataset
Images sourced from the Kaggle Dog Breed Identification dataset
Only the top 5 most frequent breeds were used
Dataset and trained model files are excluded from the repository

⚠️ Note
The trained .h5 model file is not included due to size limitations
You can retrain the model using the provided notebook

🛠️ Technologies Used
Python 3.10
TensorFlow / Keras
MobileNetV2
NumPy, Pandas, Scikit-learn
Gradio
Matplotlib

📌 Future Improvements
Support for more dog breeds
Model fine-tuning for higher accuracy
Webcam input support
Deployment on Hugging Face Spaces or cloud platform
