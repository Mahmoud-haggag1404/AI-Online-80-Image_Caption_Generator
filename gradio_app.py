import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf
import pickle

MODEL_PATH = r"C:\Users\uamaha01\Downloads\AI project\caption_model.keras"
TOKENIZER_PATH = r"C:\Users\uamaha01\Downloads\AI project\tokenizer.pkl"
MAX_LENGTH_PATH = r"C:\Users\uamaha01\Downloads\AI project\max_length.txt"

# Load model (no custom_objects needed for .keras format)
model = tf.keras.models.load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)
with open(MAX_LENGTH_PATH, "r") as f:
    max_length = int(f.read().strip())

from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input as inception_preprocess
cnn_model = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
target_size = (299, 299)
preprocess_fn = inception_preprocess

def generate_caption(model, tokenizer, photo_feature, max_length):
    in_text = "startseq"
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = tf.keras.preprocessing.sequence.pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([photo_feature, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = None
        for w, idx in tokenizer.word_index.items():
            if idx == yhat:
                word = w
                break
        if word is None or word == "endseq":
            break
        in_text += " " + word
    return in_text.replace("startseq", "").replace("endseq", "").strip()

def caption_image(img):
    img = img.convert("RGB")
    img_resized = img.resize(target_size)
    x = np.expand_dims(np.array(img_resized), axis=0)
    x = preprocess_fn(x)
    photo_feature = cnn_model.predict(x, verbose=0)
    if len(photo_feature.shape) == 1:
        photo_feature = photo_feature.reshape((1, -1))
    caption = generate_caption(model, tokenizer, photo_feature, max_length)
    return caption

demo = gr.Interface(
    fn=caption_image,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Image Caption Generator",
    description="Upload an image and get an AI-generated caption."
)

if __name__ == "__main__":
    demo.launch()