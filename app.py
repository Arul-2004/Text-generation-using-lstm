from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
import os

app = Flask(__name__)
CORS(app)

# Load the model once
MODEL_PATH = 'numpy_poetry_model.pkl'

def load_poetry_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

model_data = load_poetry_model()

def generate_poetry_func(seed_char, length=100):
    if not model_data:
        return "Model not found. Please train the model first."
        
    Wxh, Whh, Why = model_data['Wxh'], model_data['Whh'], model_data['Why']
    bh, by = model_data['bh'], model_data['by']
    char_to_ix, ix_to_char = model_data['char_to_ix'], model_data['ix_to_char']
    vocab_size, hidden_size = model_data['vocab_size'], model_data['hidden_size']
    
    h = np.zeros((hidden_size, 1))
    x = np.zeros((vocab_size, 1))
    x[char_to_ix.get(seed_char, 0)] = 1
    
    ixes = []
    for t in range(length):
        h = np.tanh(np.dot(Wxh, x) + np.dot(Whh, h) + bh)
        y = np.dot(Why, h) + by
        p = np.exp(y) / np.sum(np.exp(y))
        ix = np.random.choice(range(vocab_size), p=p.ravel())
        x = np.zeros((vocab_size, 1))
        x[ix] = 1
        ixes.append(ix)
        
    return ''.join(ix_to_char[ix] for ix in ixes)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    seed = data.get('seed', 'T')
    length = int(data.get('length', 200))
    
    # Try to take the last character of seed if it's a string
    seed_char = seed[-1] if seed else 'T'
    
    generated_text = seed + generate_poetry_func(seed_char, length)
    return jsonify({'poetry': generated_text})

if __name__ == "__main__":
    # Ensure templates directory exists
    if not os.path.exists('templates'):
        os.makedirs('templates')
    app.run(debug=True, port=5000)
