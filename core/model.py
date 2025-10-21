# core/model.py
"""NPLM model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NPLM(nn.Module):
    """Neural Probabilistic Language Model"""
    
    def __init__(self, vocab_size, embedding_dim=50, context_size=4, hidden_dim=100):
        super().__init__()
        
        # Word embeddings (the key innovation)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Neural network layers
        self.hidden = nn.Linear(context_size * embedding_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)
        
        # Direct connections (helps learning)
        self.direct = nn.Linear(context_size * embedding_dim, vocab_size)
        
        # Initialize weights properly
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for stable training"""
        nn.init.normal_(self.embeddings.weight, std=0.1)
        
        for layer in [self.hidden, self.output, self.direct]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    
    def forward(self, context):
        # Get embeddings for context words
        x = self.embeddings(context).view(context.size(0), -1)
        
        # Pass through network
        h = torch.tanh(self.hidden(x))
        y = self.output(h) + self.direct(x)
        
        return F.log_softmax(y, dim=1)