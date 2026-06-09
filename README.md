# 📝 Next Word Predictor

The **Next Word Predictor** is a machine learning project that uses an **LSTM neural network** to predict the next word in a text sequence. It includes both a **training script** and a **Flask web application**, allowing you to train your own model and interact with it through a simple web interface.

---

## 🚀 Features
- LSTM-based model for sequence prediction.
- Flask web app for interactive text input and predictions.
- Tokenizer and trained model saved for reuse (`tokenizer.pkl`, `model.h5`).
- Lightweight design with options to limit dataset size for faster training.

---

## 🛠 Tech Stack
- **Python** (TensorFlow/Keras, NumPy, Pickle)
- **Flask** (for deployment)
- **HTML templates** (for UI)

---

## 📂 Project Structure
NextWordPredictor/
│── app.py              # Flask app for deployment
│── predict.py          # Training script
│── data.txt            # Training dataset
│── model.h5            # Saved trained model
│── tokenizer.pkl       # Saved tokenizer
│── templates/
│    └── index.html     # Web UI template
│── requirements.txt    # Dependencies
│── README.md           # Project documentation


---

## ⚙️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/next-word-predictor.git
   cd next-word-predictor
   
INSTALL DEPENDENCIES
   pip install -r requirements.txt

Training the Model
python predict.py
Running the Flask App
python app.py

Open your browser at:
http://127.0.0.1:5000/

