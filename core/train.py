# core/train.py
"""Training loop for NPLM"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np


def train_model(model, dataset, config):
    """Train the NPLM model"""
    
    # Split data
    train_size = int(0.8 * len(dataset))
    train_data, val_data = random_split(dataset, [train_size, len(dataset) - train_size])
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    train_loader = DataLoader(train_data, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=config['batch_size'])
    
    best_perplexity = float('inf')
    patience = 0
    
    # Train
    for epoch in range(config['num_epochs']):
        # Training
        model.train()
        train_loss = 0
        for context, target in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            context, target = context.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(context)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for context, target in val_loader:
                context, target = context.to(device), target.to(device)
                output = model(context)
                val_loss += criterion(output, target).item()
        
        # Results
        perplexity = np.exp(val_loss / len(val_loader))
        print(f'Epoch {epoch+1}: Perplexity: {perplexity:.1f}')
        
        # Early stopping
        if perplexity < best_perplexity:
            best_perplexity = perplexity
            patience = 0
            # Save best model
            best_model = model.state_dict().copy()
        else:
            patience += 1
            if patience >= 2:
                print(f"Early stopping at epoch {epoch+1}")
                model.load_state_dict(best_model)
                break
    
    return model