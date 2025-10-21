# scripts/evaluate.py
"""Evaluation script for trained NPLM model"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import argparse

from core.model import NPLM
from core.data import Vocabulary
from utils.evaluation import calculate_perplexity, predict_next_word
from utils.visualization import find_similar_words, plot_embeddings


def load_model(path='model.pt'):
    """Load trained model"""
    
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    vocab = checkpoint['vocab']
    config = checkpoint['config']
    
    # Recreate model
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
    parser = argparse.ArgumentParser(description='Evaluate NPLM model')
    parser.add_argument('--model', default='model.pt', help='Path to model file')
    parser.add_argument('--visualize', action='store_true', help='Show embedding visualization')
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    model, vocab = load_model(args.model)
    print(f"Model loaded. Vocabulary size: {len(vocab)}")
    
    # Interactive prediction
    print("\n" + "="*50)
    print("INTERACTIVE PREDICTION")
    print("="*50)
    print("Enter context text (or 'quit' to exit)")
    
    while True:
        context = input("\nContext: ").strip()
        if context.lower() == 'quit':
            break
        
        predict_next_word(model, vocab, context, top_k=5)
    
    # Show similar words for common keywords
    print("\n" + "="*50)
    print("WORD SIMILARITIES")
    print("="*50)
    
    keywords = ['the', 'good', 'bad', 'man', 'woman', 'king', 'queen']
    for word in keywords:
        if word in vocab.word2idx:
            find_similar_words(model, vocab, word, top_k=3)
    
    # Visualize if requested
    if args.visualize:
        print("\nVisualizing embeddings...")
        plot_embeddings(model, vocab, n_words=100)


if __name__ == "__main__":
    main()