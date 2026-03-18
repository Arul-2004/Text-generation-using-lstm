import numpy as np
import pickle

def generate_poetry_numpy(seed_char, length=200):
    with open('numpy_poetry_model.pkl', 'rb') as f:
        data = pickle.load(f)
    
    Wxh, Whh, Why = data['Wxh'], data['Whh'], data['Why']
    bh, by = data['bh'], data['by']
    char_to_ix, ix_to_char = data['char_to_ix'], data['ix_to_char']
    vocab_size, hidden_size = data['vocab_size'], data['hidden_size']
    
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

if __name__ == "__main__":
    print("Generating Poetry...")
    print(generate_poetry_numpy('T'))
