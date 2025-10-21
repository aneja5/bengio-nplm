# utils/visualization.py
"""Visualization tools for NPLM"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch


def plot_embeddings(model, vocab, n_words=100):
    """Plot word embeddings using t-SNE"""
    
    # Get embeddings
    embeddings = model.embeddings.weight.detach().cpu().numpy()
    
    # Select top words (skip special tokens)
    indices = range(2, min(n_words + 2, len(vocab)))
    selected_embeddings = embeddings[list(indices)]
    words = [vocab.idx2word[i] for i in indices]
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    embedded = tsne.fit_transform(selected_embeddings)
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(embedded[:, 0], embedded[:, 1], alpha=0.5)
    
    # Add labels for first 20 words
    for i in range(min(20, len(words))):
        plt.annotate(words[i], (embedded[i, 0], embedded[i, 1]))
    
    plt.title("Word Embeddings (t-SNE)")
    plt.show()


def find_similar_words(model, vocab, word, top_k=5):
    """Find similar words based on embeddings"""
    
    if word not in vocab.word2idx:
        print(f"'{word}' not in vocabulary")
        return
    
    # Get word embedding
    word_idx = vocab.word2idx[word]
    word_vec = model.embeddings.weight[word_idx].detach().cpu().numpy()
    
    # Calculate similarities
    embeddings = model.embeddings.weight.detach().cpu().numpy()
    similarities = []
    
    for idx in range(len(vocab)):
        if idx != word_idx and idx > 1:  # Skip special tokens
            vec = embeddings[idx]
            # Cosine similarity
            sim = np.dot(word_vec, vec) / (np.linalg.norm(word_vec) * np.linalg.norm(vec))
            similarities.append((vocab.idx2word[idx], sim))
    
    # Sort and print top k
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nWords similar to '{word}':")
    for similar_word, sim in similarities[:top_k]:
        print(f"  {similar_word}: {sim:.3f}")