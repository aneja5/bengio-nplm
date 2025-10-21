# scripts/demo.py
"""Interactive demo for NPLM"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from core.model import NPLM
from core.data import Vocabulary  # Need to import this
from utils.evaluation import predict_next_word
from utils.visualization import find_similar_words


def load_model(path='model.pt'):
    """Load trained model"""
    # Fix for PyTorch 2.6+ - need weights_only=False since we saved vocab object
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    vocab = checkpoint['vocab']
    config = checkpoint['config']
    
    model = NPLM(
        vocab_size=len(vocab),
        embedding_dim=config['model']['embedding_dim'],
        context_size=config['model']['context_size'],
        hidden_dim=config['model']['hidden_dim']
    )
    
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, vocab


def main():
    print("="*50)
    print("NPLM LANGUAGE MODEL DEMO")
    print("="*50)
    
    # Load model
    model, vocab = load_model()
    print(f"Model loaded. Vocabulary: {len(vocab)} words\n")
    
    while True:
        print("\nOptions:")
        print("1. Predict next word")
        print("2. Find similar words")
        print("3. Quit")
        
        choice = input("\nChoice (1-3): ").strip()
        
        if choice == '1':
            context = input("Enter context (3-4 words): ")
            predict_next_word(model, vocab, context, top_k=5)
            
        elif choice == '2':
            word = input("Enter word: ").lower()
            if word in vocab.word2idx:
                find_similar_words(model, vocab, word, top_k=5)
            else:
                print(f"'{word}' not in vocabulary")
                
        elif choice == '3':
            break
            
    print("\nGoodbye!")


if __name__ == "__main__":
    main()