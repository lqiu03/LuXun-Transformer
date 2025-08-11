"""
Basic training example for Lu Xun Transformer
Simplified version without checkpoint recovery for educational purposes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import math
from tqdm import tqdm

def create_sample_data():
    """Create sample Lu Xun data for demonstration"""
    sample_texts = [
        "鲁迅先生是中国现代文学的奠基人之一，他的作品深刻地反映了那个时代的社会现实。" * 20,
        "在那个黑暗的年代，鲁迅用他犀利的笔锋，揭露了社会的种种弊端，唤醒了民众的觉悟。" * 18,
        "《呐喊》、《彷徨》、《朝花夕拾》等作品，至今仍然具有强烈的现实意义和艺术价值。" * 16,
        "鲁迅的文字如明灯一般，照亮了前进的道路，指引着后人不断前行。" * 14,
        "他笔下的阿Q、孔乙己、祥林嫂等人物形象，生动地展现了旧中国的社会面貌。" * 12,
    ]
    return sample_texts

class ChineseCharTokenizer:
    """Simple character-level tokenizer for Chinese text"""
    
    def __init__(self, texts, max_vocab_size=8000):
        self.special_tokens = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
        self.build_vocab(texts, max_vocab_size)
    
    def build_vocab(self, texts, max_vocab_size):
        char_counter = Counter(''.join(texts))
        self.char2id = self.special_tokens.copy()
        
        available_slots = max_vocab_size - len(self.special_tokens)
        most_common_chars = char_counter.most_common(available_slots)
        
        for char, _ in most_common_chars:
            if char not in self.char2id:
                self.char2id[char] = len(self.char2id)
        
        self.id2char = {v: k for k, v in self.char2id.items()}
    
    def encode(self, text, add_special_tokens=True):
        tokens = [self.char2id['<BOS>']] if add_special_tokens else []
        tokens.extend([self.char2id.get(char, self.char2id['<UNK>']) for char in text])
        if add_special_tokens:
            tokens.append(self.char2id['<EOS>'])
        return tokens
    
    def decode(self, token_ids, skip_special_tokens=True):
        chars = []
        for token_id in token_ids:
            char = self.id2char.get(token_id, '<UNK>')
            if skip_special_tokens and char in self.special_tokens:
                continue
            chars.append(char)
        return ''.join(chars)
    
    def get_vocab_size(self):
        return len(self.char2id)

class SimpleTransformer(nn.Module):
    """Simplified Transformer for demonstration"""
    
    def __init__(self, vocab_size, hidden_dim=512, num_layers=6, num_heads=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Embedding(512, hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        x = self.transformer(x, mask=mask.to(input_ids.device))
        
        return self.lm_head(x)

def main():
    print("🚀 Basic Lu Xun Transformer Training Example")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    texts = create_sample_data()
    tokenizer = ChineseCharTokenizer(texts)
    
    model = SimpleTransformer(tokenizer.get_vocab_size()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    
    model.train()
    for epoch in range(10):
        total_loss = 0
        for text in texts:
            tokens = tokenizer.encode(text)[:512]  # Truncate to max length
            if len(tokens) < 2:
                continue
                
            input_ids = torch.tensor(tokens[:-1]).unsqueeze(0).to(device)
            labels = torch.tensor(tokens[1:]).unsqueeze(0).to(device)
            
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(texts)
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")
    
    model.eval()
    prompt = "鲁迅"
    input_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0).to(device)
    
    with torch.no_grad():
        for _ in range(50):
            logits = model(input_ids)
            next_token = torch.multinomial(F.softmax(logits[0, -1], dim=-1), 1)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
    
    generated_text = tokenizer.decode(input_ids[0].cpu().tolist())
    print(f"\nGenerated text: {generated_text}")

if __name__ == "__main__":
    main()
