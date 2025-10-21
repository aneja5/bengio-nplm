# utils/evaluation.py
"""Evaluation metrics for NPLM"""

import torch
import numpy as np
from torch.utils.data import DataLoader


def calculate_perplexity(model, dataset, batch_size=64):
    """Calculate perplexity on a dataset"""
    
    device = next(model.parameters()).device
    dataloader = DataLoader(dataset, batch_size=batch_size)
    criterion = torch.nn.NLLLoss()
    
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for context, target in dataloader:
            context = context.to(device)
            target = target.to(device)
            
            output = model(context)
            loss = criterion(output, target)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    perplexity = np.exp(avg_loss)
    
    return perplexity


def predict_next_word(model, vocab, context_text, top_k=5):
    """Predict next word given context"""
    
    # Encode context
    words = context_text.lower().split()
    context_size = model.hidden.in_features // model.embeddings.embedding_dim
    
    # Pad or trim to context size
    if len(words) < context_size:
        words = ['<pad>'] * (context_size - len(words)) + words
    else:
        words = words[-context_size:]
    
    # Convert to indices
    indices = [vocab.word2idx.get(w, 1) for w in words]
    context = torch.tensor([indices])
    
    # Predict
    model.eval()
    with torch.no_grad():
        output = model(context)
        probs = torch.exp(output[0])
        top_probs, top_indices = torch.topk(probs, top_k)
    
    # Print predictions
    print(f"\nContext: '{context_text}'")
    print("Predictions:")
    for i in range(top_k):
        word = vocab.idx2word[top_indices[i].item()]
        prob = top_probs[i].item()
        print(f"  {word}: {prob:.3f}")