# core/data.py
"""Simple data handling for NPLM"""

import torch
from torch.utils.data import Dataset
from collections import Counter
import re


class Vocabulary:
    """Simple vocabulary mapping"""
    
    def __init__(self, texts, max_size=5000):
        # Count words with better tokenization
        words = []
        for text in texts:
            # Simple English tokenization
            text = text.lower()
            # Keep only letters and spaces
            text = re.sub(r'[^a-z\s]', ' ', text)
            tokens = text.split()
            words.extend(tokens)
        
        # Build vocab from most common words
        self.word2idx = {'<pad>': 0, '<unk>': 1}
        for word, count in Counter(words).most_common(max_size - 2):
            if count >= 2:  # Only keep words that appear at least twice
                self.word2idx[word] = len(self.word2idx)
        
        self.idx2word = {i: w for w, i in self.word2idx.items()}
    
    def encode(self, text):
        """Convert text to indices"""
        # Same tokenization as in __init__
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = text.split()
        return [self.word2idx.get(w, 1) for w in tokens]
    
    def __len__(self):
        return len(self.word2idx)


class NPLMDataset(Dataset):
    """Dataset for NPLM training"""
    
    def __init__(self, texts, vocab, context_size=4):
        self.vocab = vocab
        self.examples = []
        
        # Create n-grams
        for text in texts:
            words = vocab.encode(text)
            if len(words) < context_size + 1:
                continue  # Skip short texts
                
            words = [0] * context_size + words  # Pad beginning
            
            for i in range(context_size, len(words)):
                context = words[i-context_size:i]
                target = words[i]
                self.examples.append((context, target))
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        context, target = self.examples[idx]
        return torch.tensor(context), torch.tensor(target)