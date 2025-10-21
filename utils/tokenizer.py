# utils/tokenizer.py
"""Tokenizer for code and text"""

import re


def tokenize_code(text):
    """Tokenize Python code"""
    
    # Convert to lowercase
    text = text.lower()
    
    # Add spaces around operators and punctuation
    text = re.sub(r'([=+\-*/(){}[\],.:;!?<>])', r' \1 ', text)
    
    # Split on whitespace
    tokens = text.split()
    
    return tokens


def tokenize_simple(text):
    """Simple whitespace tokenization"""
    return text.lower().split()


# Default tokenizer
tokenize = tokenize_code