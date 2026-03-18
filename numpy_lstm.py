import numpy as np
import pickle
import os

class SimpleLSTM:
    def __init__(self, vocab_size, hidden_size=128, seq_length=25):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.seq_length = seq_length
        
        # Initialize weights
        self.Wxh = np.random.randn(hidden_size, vocab_size) * 0.01
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.Why = np.random.randn(vocab_size, hidden_size) * 0.01
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((vocab_size, 1))

    def forward(self, inputs, hprev):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(hprev)
        for t in range(len(inputs)):
            xs[t] = np.zeros((self.vocab_size, 1))
            xs[t][inputs[t]] = 1
            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t-1]) + self.bh)
            ys[t] = np.dot(self.Why, hs[t]) + self.by
            ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))
        return xs, hs, ps

    def loss(self, inputs, targets, hprev):
        xs, hs, ps = self.forward(inputs, hprev)
        loss = 0
        dWxh, dWhh, dWhy = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.Why)
        dbh, dby = np.zeros_like(self.bh), np.zeros_like(self.by)
        dhnext = np.zeros_like(hs[0])
        
        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            loss += -np.log(ps[t][targets[t], 0])
            dWhy += np.dot(dy, hs[t].T)
            dby += dy
            dh = np.dot(self.Why.T, dy) + dhnext
            dhraw = (1 - hs[t] * hs[t]) * dh
            dbh += dhraw
            dWxh += np.dot(dhraw, xs[t].T)
            dWhh += np.dot(dhraw, hs[t-1].T)
            dhnext = np.dot(self.Whh.T, dhraw)
            
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -5, 5, out=dparam)
        return loss, dWxh, dWhh, dWhy, dbh, dby, hs[len(inputs)-1]

    def sample(self, h, seed_ix, n):
        x = np.zeros((self.vocab_size, 1))
        x[seed_ix] = 1
        ixes = []
        for t in range(n):
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)
            y = np.dot(self.Why, h) + self.by
            p = np.exp(y) / np.sum(np.exp(y))
            ix = np.random.choice(range(self.vocab_size), p=p.ravel())
            x = np.zeros((self.vocab_size, 1))
            x[ix] = 1
            ixes.append(ix)
        return ixes

def train_numpy_lstm(data_path, epochs=10000):
    data = open(data_path, 'r', encoding='utf-8').read()
    chars = list(set(data))
    data_size, vocab_size = len(data), len(chars)
    char_to_ix = { ch:i for i,ch in enumerate(chars) }
    ix_to_char = { i:ch for i,ch in enumerate(chars) }
    
    hidden_size = 100
    seq_length = 25
    learning_rate = 1e-1
    model = SimpleLSTM(vocab_size, hidden_size, seq_length)
    
    n, p = 0, 0
    mWxh, mWhh, mWhy = np.zeros_like(model.Wxh), np.zeros_like(model.Whh), np.zeros_like(model.Why)
    mbh, mby = np.zeros_like(model.bh), np.zeros_like(model.by)
    hprev = np.zeros((hidden_size, 1))
    
    for epoch in range(epochs):
        if p+seq_length+1 >= len(data) or n == 0:
            hprev = np.zeros((hidden_size, 1))
            p = 0
            
        inputs = [char_to_ix[ch] for ch in data[p:p+seq_length]]
        targets = [char_to_ix[ch] for ch in data[p+1:p+seq_length+1]]
        
        loss, dWxh, dWhh, dWhy, dbh, dby, hprev = model.loss(inputs, targets, hprev)
        
        # Adagrad update
        for param, dparam, mem in zip([model.Wxh, model.Whh, model.Why, model.bh, model.by], 
                                      [dWxh, dWhh, dWhy, dbh, dby], 
                                      [mWxh, mWhh, mWhy, mbh, mby]):
            mem += dparam * dparam
            param += -learning_rate * dparam / np.sqrt(mem + 1e-8)
            
        p += seq_length
        n += 1
        
        if epoch % 1000 == 0:
            print(f'Epoch {epoch}, Loss: {loss:.4f}')
            sample_ix = model.sample(hprev, inputs[0], 200)
            txt = ''.join(ix_to_char[ix] for ix in sample_ix)
            print(f'----\n {txt} \n----')
            
    # Save model
    with open('numpy_poetry_model.pkl', 'wb') as f:
        pickle.dump({
            'Wxh': model.Wxh, 'Whh': model.Whh, 'Why': model.Why,
            'bh': model.bh, 'by': model.by,
            'char_to_ix': char_to_ix, 'ix_to_char': ix_to_char,
            'vocab_size': vocab_size, 'hidden_size': hidden_size
        }, f)

if __name__ == "__main__":
    train_numpy_lstm('data/poems.txt')
