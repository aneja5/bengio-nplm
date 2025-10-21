# scripts/train.py
"""Main training script for NPLM"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
from datasets import load_dataset

from core.model import NPLM
from core.data import Vocabulary, NPLMDataset
from core.train import train_model
from utils.visualization import plot_embeddings, find_similar_words
from utils.evaluation import calculate_perplexity


def load_english_data():
    """Load simple English text dataset from Hugging Face"""
    
    print("Loading dataset...")
    # Using WikiText-2 - simple English Wikipedia text
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    
    # Extract text passages
    texts = []
    for item in dataset:
        text = item['text'].strip()
        # Filter out empty lines and headers
        if text and len(text) > 50 and not text.startswith('='):
            texts.append(text)
    
    # Limit to first 5000 texts for quick training
    texts = texts[:5000]
    
    print(f"Loaded {len(texts)} text passages")
    return texts


def main():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data - CHANGED TO ENGLISH
    texts = load_english_data()
    
    # Build vocabulary
    print("\nBuilding vocabulary...")
    vocab = Vocabulary(texts, max_size=config['data']['max_vocab'])
    print(f"Vocabulary size: {len(vocab)}")
    
    # Create dataset
    print("\nCreating n-grams...")
    dataset = NPLMDataset(texts, vocab, context_size=config['model']['context_size'])
    print(f"Total n-grams: {len(dataset)}")
    
    # Create model
    model = NPLM(
        vocab_size=len(vocab),
        embedding_dim=config['model']['embedding_dim'],
        context_size=config['model']['context_size'],
        hidden_dim=config['model']['hidden_dim']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    
    # Train
    print("\nTraining model...")
    print("-" * 50)
    model = train_model(model, dataset, config['training'])
    
    # Evaluate
    print("\n" + "="*50)
    print("EVALUATION")
    print("="*50)
    
    # Calculate final perplexity
    final_perplexity = calculate_perplexity(model, dataset)
    print(f"Final Perplexity: {final_perplexity:.2f}")
    
    # Test similar words - ENGLISH WORDS NOW
    test_words = ['king', 'queen', 'man', 'woman', 'good', 'bad', 'big', 'small']
    for word in test_words:
        if word in vocab.word2idx:
            find_similar_words(model, vocab, word, top_k=3)
    
    # Visualize embeddings
    print("\nVisualizing embeddings...")
    plot_embeddings(model, vocab, n_words=100)
    
    # Save model
    print("\nSaving model...")
    torch.save({
        'model': model.state_dict(),
        'vocab': vocab,
        'config': config
    }, 'model.pt')
    print("Model saved to model.pt")


if __name__ == "__main__":
    main()