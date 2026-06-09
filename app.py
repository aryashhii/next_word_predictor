from flask import Flask, render_template, request
import tensorflow as tf
from keras.preprocessing.sequence import pad_sequences
import pickle

model = tf.keras.models.load_model("model.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_seq_len = 10  

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    predicted_word = ""
    if request.method == "POST":
        input_text = request.form["input_text"]
        if input_text.strip():
            try:
                token_list = tokenizer.texts_to_sequences([input_text])[0]
                token_list = pad_sequences([token_list], maxlen=max_seq_len - 1, padding='pre')
                predicted_probs = model.predict(token_list, verbose=0)
                predicted_index = predicted_probs.argmax()
                for word, index in tokenizer.word_index.items():
                    if index == predicted_index:
                        predicted_word = word
                        break
            except Exception as e:
                predicted_word = f"(Error: {str(e)})"
        else:
            predicted_word = "Please enter a word!"
    return render_template("index.html", predicted_word=predicted_word)

if __name__ == "__main__":
    app.run(debug=True)
