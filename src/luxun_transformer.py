import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import json
from tqdm import tqdm
import warnings
import math
import os
import time
import pickle
from typing import List, Dict, Optional, Tuple
warnings.filterwarnings('ignore')

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_tesla_t4():
    """Optimize settings for Tesla T4 GPU"""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
        
        device_props = torch.cuda.get_device_properties(0)
        print(f"🚀 Tesla T4 GPU detected: {device_props.name}")
        print(f"💾 GPU Memory: {device_props.total_memory / 1024**3:.1f} GB")
        print(f"⚡ TF32 acceleration enabled for faster training")
        return True
    return False

def setup_checkpoint_system():
    """Setup checkpoint directories and Google Drive integration"""
    checkpoint_dirs = [
        '/content/checkpoints',  # Local Colab storage
    ]
    
    drive_mounted = False
    try:
        from google.colab import drive
        if not os.path.exists('/content/drive'):
            print("📁 Mounting Google Drive for persistent storage...")
            drive.mount('/content/drive')
        
        if os.path.exists('/content/drive/MyDrive'):
            checkpoint_dirs.append('/content/drive/MyDrive/luxun_checkpoints')
            drive_mounted = True
            print("✅ Google Drive mounted successfully")
        else:
            print("⚠️ Google Drive not accessible")
    except Exception as e:
        print(f"⚠️ Could not mount Google Drive: {e}")
    
    for checkpoint_dir in checkpoint_dirs:
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f"📁 Checkpoint directory ready: {checkpoint_dir}")
    
    return checkpoint_dirs, drive_mounted

class CheckpointManager:
    """Manages model checkpoints with automatic saving and recovery"""
    
    def __init__(self, checkpoint_dirs: List[str], save_interval: int = 50):
        self.checkpoint_dirs = checkpoint_dirs
        self.save_interval = save_interval
        self.best_val_ppl = float('inf')
        
    def save_checkpoint(self, model, optimizer, scheduler, tokenizer, epoch, global_step, 
                       val_ppl, config, is_best=False, force_save=False):
        """Save model checkpoint to all available locations"""
        if not (global_step % self.save_interval == 0 or is_best or force_save):
            return
        
        checkpoint_data = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'tokenizer_vocab': tokenizer.char2id,
            'config': config,
            'epoch': epoch,
            'global_step': global_step,
            'val_ppl': val_ppl,
            'best_val_ppl': self.best_val_ppl,
            'timestamp': time.time()
        }
        
        saved_paths = []
        for checkpoint_dir in self.checkpoint_dirs:
            try:
                if not os.path.exists(checkpoint_dir):
                    continue
                    
                checkpoint_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pt')
                torch.save(checkpoint_data, checkpoint_path)
                saved_paths.append(checkpoint_path)
                
                if is_best:
                    best_path = os.path.join(checkpoint_dir, 'best_checkpoint.pt')
                    torch.save(checkpoint_data, best_path)
                    self.best_val_ppl = val_ppl
                    print(f"🏆 New best model saved! PPL: {val_ppl:.2f}")
                
                if global_step % (self.save_interval * 10) == 0:
                    milestone_path = os.path.join(checkpoint_dir, f'checkpoint_step_{global_step}.pt')
                    torch.save(checkpoint_data, milestone_path)
                    
            except Exception as e:
                print(f"⚠️ Failed to save to {checkpoint_dir}: {e}")
        
        if saved_paths:
            print(f"💾 Checkpoint saved at step {global_step} (PPL: {val_ppl:.2f})")
    
    def load_latest_checkpoint(self, model, optimizer, scheduler, tokenizer):
        """Load the most recent checkpoint"""
        for checkpoint_dir in self.checkpoint_dirs:
            checkpoint_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pt')
            if os.path.exists(checkpoint_path):
                try:
                    print(f"🔄 Loading checkpoint from {checkpoint_path}")
                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    
                    model.load_state_dict(checkpoint['model_state_dict'])
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    tokenizer.char2id = checkpoint['tokenizer_vocab']
                    tokenizer.id2char = {v: k for k, v in tokenizer.char2id.items()}
                    
                    self.best_val_ppl = checkpoint['best_val_ppl']
                    
                    print(f"✅ Resumed from epoch {checkpoint['epoch']}, step {checkpoint['global_step']}")
                    print(f"📊 Previous best PPL: {self.best_val_ppl:.2f}")
                    
                    return checkpoint['epoch'], checkpoint['global_step'], checkpoint['config']
                except Exception as e:
                    print(f"⚠️ Failed to load checkpoint from {checkpoint_path}: {e}")
                    continue
        
        print("📝 No checkpoint found, starting fresh training")
        return 0, 0, None

class ChineseCharTokenizer:
    """Character-level tokenizer optimized for Chinese text"""
    
    def __init__(self, texts: List[str] = None, max_vocab_size: int = 8000):
        self.max_vocab_size = max_vocab_size
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,
            '<EOS>': 3
        }
        if texts:
            self.build_vocab(texts)
    
    def build_vocab(self, texts: List[str]):
        """Build character vocabulary with frequency weighting"""
        print("🔤 Building Chinese character vocabulary...")
        
        char_counter = Counter()
        for text in texts:
            char_counter.update(text)
        
        self.char_freq = char_counter
        print(f"📊 Found {len(char_counter)} unique characters")
        
        self.char2id = self.special_tokens.copy()
        
        available_slots = self.max_vocab_size - len(self.special_tokens)
        most_common_chars = char_counter.most_common(available_slots)
        
        for char, freq in most_common_chars:
            if char not in self.char2id:
                self.char2id[char] = len(self.char2id)
        
        self.id2char = {v: k for k, v in self.char2id.items()}
        
        print(f"✅ Vocabulary built: {len(self.char2id)} characters")
        print(f"📈 Coverage: {len(self.char2id)}/{len(char_counter)} characters")
    
    def encode(self, text: str, add_special_tokens: bool = True, max_length: Optional[int] = None) -> List[int]:
        """Convert text to token IDs"""
        tokens = []
        
        if add_special_tokens:
            tokens.append(self.char2id['<BOS>'])
        
        for char in text:
            tokens.append(self.char2id.get(char, self.char2id['<UNK>']))
        
        if add_special_tokens:
            tokens.append(self.char2id['<EOS>'])
        
        if max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]
            if add_special_tokens:
                tokens[-1] = self.char2id['<EOS>']
        
        return tokens
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back to text"""
        chars = []
        for token_id in token_ids:
            char = self.id2char.get(token_id, '<UNK>')
            if skip_special_tokens and char in self.special_tokens:
                continue
            chars.append(char)
        return ''.join(chars)
    
    def get_vocab_size(self):
        return len(self.char2id)

def create_sliding_window_sequences(texts: List[str], tokenizer: ChineseCharTokenizer, 
                                  seq_len: int = 512, stride: int = 128) -> List[List[int]]:
    """Create overlapping sequences using sliding window approach"""
    print(f"🪟 Creating sliding window sequences (seq_len={seq_len}, stride={stride})")
    
    all_sequences = []
    total_chars = 0
    
    for text in texts:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        total_chars += len(encoded)
        
        if len(encoded) < seq_len:
            if len(encoded) > 50:
                all_sequences.append(encoded)
        else:
            for start in range(0, len(encoded) - seq_len + 1, stride):
                sequence = encoded[start:start + seq_len]
                all_sequences.append(sequence)
    
    multiplication_factor = len(all_sequences) / len(texts)
    print(f"📊 Created {len(all_sequences)} sequences from {len(texts)} texts")
    print(f"🔢 Data multiplication factor: {multiplication_factor:.1f}x")
    print(f"📝 Total characters processed: {total_chars:,}")
    
    return all_sequences

class ImprovedLuXunDataset(Dataset):
    """Dataset class for Lu Xun texts with sliding window sequences"""
    
    def __init__(self, sequences: List[List[int]], seq_len: int = 512):
        self.sequences = sequences
        self.seq_len = seq_len
        
        self.processed_sequences = []
        for seq in sequences:
            if len(seq) >= 2:
                if len(seq) > seq_len:
                    seq = seq[:seq_len]
                self.processed_sequences.append(seq)
        
        print(f"📚 Dataset ready: {len(self.processed_sequences)} sequences")
    
    def __len__(self):
        return len(self.processed_sequences)
    
    def __getitem__(self, idx):
        sequence = self.processed_sequences[idx]
        
        if len(sequence) < 2:
            sequence = sequence + [0] * (2 - len(sequence))
        
        input_ids = sequence[:-1]
        labels = sequence[1:]
        
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'labels': labels
        }

class SimpleMultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0
        
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        attn_weights.masked_fill_(causal_mask.to(x.device), float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_dim)
        
        return self.out_proj(out)

class SimpleFeedForward(nn.Module):
    def __init__(self, hidden_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))

class SimpleTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = SimpleMultiHeadAttention(hidden_dim, num_heads, dropout)
        self.feed_forward = SimpleFeedForward(hidden_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        attn_out = self.attention(self.norm1(x))
        x = x + self.dropout(attn_out)
        ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        return x

class ImprovedLuXunTransformer(nn.Module):
    """Improved Transformer model for Lu Xun style text generation"""
    
    def __init__(self, vocab_size: int, hidden_dim: int = 512, num_layers: int = 6, 
                 num_heads: int = 8, ff_dim: int = 2048, max_seq_len: int = 512, 
                 dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        
        self.transformer_blocks = nn.ModuleList([
            SimpleTransformerBlock(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        x = self.dropout(x)
        
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits

def create_enhanced_sample_data():
    """Create enhanced sample Lu Xun data for demonstration"""
    sample_texts = [
        "鲁迅先生是中国现代文学的奠基人之一，他的作品深刻地反映了那个时代的社会现实。" * 50,
        "在那个黑暗的年代，鲁迅用他犀利的笔锋，揭露了社会的种种弊端，唤醒了民众的觉悟。" * 45,
        "《呐喊》、《彷徨》、《朝花夕拾》等作品，至今仍然具有强烈的现实意义和艺术价值。" * 40,
        "鲁迅的文字如明灯一般，照亮了前进的道路，指引着后人不断前行。" * 35,
        "他笔下的阿Q、孔乙己、祥林嫂等人物形象，生动地展现了旧中国的社会面貌。" * 30,
    ]
    
    print("📝 Using enhanced sample Lu Xun data for demonstration")
    print(f"📊 Sample data: {len(sample_texts)} texts, avg length: {np.mean([len(t) for t in sample_texts]):.0f} chars")
    
    return sample_texts

def improved_train_step(model, batch, optimizer, device, gradient_accumulation_steps=1):
    """Improved training step with gradient accumulation"""
    model.train()
    
    input_ids = batch['input_ids'].to(device)
    labels = batch['labels'].to(device)
    
    logits = model(input_ids)
    
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)), 
        labels.view(-1), 
        ignore_index=-100
    )
    
    loss = loss / gradient_accumulation_steps
    loss.backward()
    
    return loss.item() * gradient_accumulation_steps

def improved_evaluate_model(model, val_loader, device, tokenizer):
    """Improved evaluation with better metrics"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                labels.view(-1), 
                ignore_index=-100,
                reduction='sum'
            )
            
            valid_tokens = (labels != -100).sum().item()
            total_loss += loss.item()
            total_tokens += valid_tokens
    
    if total_tokens == 0:
        return float('inf')
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity

def generate_text(model, tokenizer, prompt: str, max_length: int = 100, 
                 temperature: float = 0.8, device: str = 'cuda'):
    """Generate text using the trained model"""
    model.eval()
    
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    generated = input_ids
    
    with torch.no_grad():
        for _ in range(max_length):
            if generated.size(1) >= model.max_seq_len:
                break
                
            logits = model(generated)
            next_token_logits = logits[0, -1, :] / temperature
            
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            
            if next_token.item() == tokenizer.char2id.get('<EOS>', -1):
                break
    
    generated_text = tokenizer.decode(generated[0].cpu().tolist())
    return generated_text

def main():
    """Main training function with enhanced checkpoint recovery"""
    print("🚀 ENHANCED LU XUN TRANSFORMER WITH CHECKPOINT RECOVERY")
    print("=" * 80)
    
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    if device.type == 'cuda':
        setup_tesla_t4()
    
    checkpoint_dirs, drive_mounted = setup_checkpoint_system()
    checkpoint_manager = CheckpointManager(checkpoint_dirs, save_interval=50)
    
    config = {
        'vocab_size': 8000,
        'hidden_dim': 512,
        'num_layers': 6,
        'num_heads': 8,
        'ff_dim': 2048,
        'max_seq_len': 512,
        'dropout': 0.1,
        'batch_size': 1,
        'gradient_accumulation_steps': 32,
        'num_epochs': 100,
        'learning_rate': 5e-4,
        'min_lr': 1e-5,
        'warmup_steps': 200,
        'sliding_window_stride': 128,
    }
    
    try:
        from google.colab import files
        uploaded = files.upload()
        csv_file = list(uploaded.keys())[0]
        df = pd.read_csv(csv_file)
        
        text_columns = ['text', 'content', 'context', 'paragraph', 'body']
        text_column = None
        for col in text_columns:
            if col in df.columns:
                text_column = col
                break
        
        if text_column is None:
            raise ValueError(f"No recognized text column found. Available columns: {list(df.columns)}")
        
        all_texts = df[text_column].dropna().astype(str).tolist()
        print(f"📚 Loaded {len(all_texts)} texts from uploaded dataset")
        
    except Exception as e:
        print(f"⚠️ Could not load uploaded dataset: {e}")
        print("📝 Using enhanced sample data instead")
        all_texts = create_enhanced_sample_data()
    
    tokenizer = ChineseCharTokenizer(all_texts, max_vocab_size=config['vocab_size'])
    config['vocab_size'] = tokenizer.get_vocab_size()
    
    sequences = create_sliding_window_sequences(
        all_texts, tokenizer, 
        seq_len=config['max_seq_len'], 
        stride=config['sliding_window_stride']
    )
    
    train_size = int(0.8 * len(sequences))
    val_size = int(0.1 * len(sequences))
    
    train_sequences = sequences[:train_size]
    val_sequences = sequences[train_size:train_size + val_size]
    test_sequences = sequences[train_size + val_size:]
    
    train_dataset = ImprovedLuXunDataset(train_sequences, config['max_seq_len'])
    val_dataset = ImprovedLuXunDataset(val_sequences, config['max_seq_len'])
    
    def collate_fn(batch):
        max_len = max(len(item['input_ids']) for item in batch)
        
        input_ids = []
        labels = []
        
        for item in batch:
            input_seq = item['input_ids']
            label_seq = item['labels']
            
            pad_len = max_len - len(input_seq)
            if pad_len > 0:
                input_seq = torch.cat([input_seq, torch.zeros(pad_len, dtype=torch.long)])
                label_seq = torch.cat([label_seq, torch.full((pad_len,), -100, dtype=torch.long)])
            
            input_ids.append(input_seq)
            labels.append(label_seq)
        
        return {
            'input_ids': torch.stack(input_ids),
            'labels': torch.stack(labels)
        }
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    print(f"📊 Training Configuration Analysis:")
    print(f"  Steps per epoch: {len(train_loader)}")
    total_steps = len(train_loader) * config['num_epochs']
    print(f"  Total training steps: {total_steps}")
    print(f"  Target achieved: {'✅' if total_steps >= 2000 else '❌'} (need 2000+)")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Validation fixed: {'✅' if len(val_loader) > 0 else '❌'} (need >0 batches)")
    
    model = ImprovedLuXunTransformer(**{k: v for k, v in config.items() 
                                      if k in ['vocab_size', 'hidden_dim', 'num_layers', 
                                              'num_heads', 'ff_dim', 'max_seq_len', 'dropout']})
    model.to(device)
    
    print(f"🧠 Model Parameters: {model.count_parameters():,}")
    print(f"📏 Parameter limit check: {'✅' if model.count_parameters() <= 50_000_000 else '❌'} (≤50M)")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=0.01)
    
    total_steps = len(train_loader) * config['num_epochs']
    warmup_steps = config['warmup_steps']
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return config['min_lr']/config['learning_rate'] + 0.5 * (1 - config['min_lr']/config['learning_rate']) * (1 + math.cos(math.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    start_epoch, global_step, loaded_config = checkpoint_manager.load_latest_checkpoint(
        model, optimizer, scheduler, tokenizer
    )
    
    if loaded_config:
        print("🔄 Resuming training from checkpoint")
    else:
        print("🆕 Starting fresh training")
    
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    train_losses = []
    val_perplexities = []
    learning_rates = []
    
    print(f"\n🎯 Starting training for {config['num_epochs']} epochs...")
    print(f"📊 Data multiplication factor: {len(sequences)/len(all_texts):.1f}x")
    
    for epoch in range(start_epoch, config['num_epochs']):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']}")
        
        for batch_idx, batch in enumerate(progress_bar):
            if device.type == 'cuda' and scaler:
                with torch.cuda.amp.autocast():
                    loss = improved_train_step(model, batch, optimizer, device, 
                                             config['gradient_accumulation_steps'])
            else:
                loss = improved_train_step(model, batch, optimizer, device, 
                                         config['gradient_accumulation_steps'])
            
            epoch_loss += loss
            
            if (batch_idx + 1) % config['gradient_accumulation_steps'] == 0:
                if device.type == 'cuda' and scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                
                current_lr = scheduler.get_last_lr()[0]
                learning_rates.append(current_lr)
                
                progress_bar.set_postfix({
                    'loss': f'{loss:.4f}',
                    'lr': f'{current_lr:.2e}',
                    'step': global_step
                })
                
                if global_step in [500, 1000, 2000]:
                    print(f"\n🎯 MILESTONE: Step {global_step} reached!")
                    val_ppl = improved_evaluate_model(model, val_loader, device, tokenizer)
                    print(f"Milestone {global_step} - Loss: {loss:.3f}, Perplexity: {val_ppl:.1f}")
                    
                    sample_text = generate_text(model, tokenizer, "鲁迅", max_length=50, device=device)
                    print(f"📝 Sample: {sample_text}")
                    
                    checkpoint_manager.save_checkpoint(
                        model, optimizer, scheduler, tokenizer, epoch, global_step,
                        val_ppl, config, force_save=True
                    )
        
        avg_epoch_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_epoch_loss)
        
        if (epoch + 1) % 10 == 0 or epoch == config['num_epochs'] - 1:
            val_ppl = improved_evaluate_model(model, val_loader, device, tokenizer)
            val_perplexities.append(val_ppl)
            
            is_best = val_ppl < checkpoint_manager.best_val_ppl
            checkpoint_manager.save_checkpoint(
                model, optimizer, scheduler, tokenizer, epoch, global_step,
                val_ppl, config, is_best=is_best
            )
            
            print(f"\nEpoch {epoch+1} - Loss: {avg_epoch_loss:.4f}, Val PPL: {val_ppl:.2f}")
            
            sample_text = generate_text(model, tokenizer, "鲁迅", max_length=100, device=device)
            print(f"📝 Generated sample: {sample_text}")
    
    print("\n🎉 Training completed!")
    
    final_val_ppl = improved_evaluate_model(model, val_loader, device, tokenizer)
    print(f"📊 Final validation perplexity: {final_val_ppl:.2f}")
    
    checkpoint_manager.save_checkpoint(
        model, optimizer, scheduler, tokenizer, config['num_epochs'], global_step,
        final_val_ppl, config, force_save=True
    )
    
    print("\n📝 Generating final samples:")
    test_prompts = ["鲁迅", "中国", "文学", "社会"]
    for prompt in test_prompts:
        generated = generate_text(model, tokenizer, prompt, max_length=150, device=device)
        print(f"Prompt '{prompt}': {generated}")
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    if val_perplexities:
        plt.subplot(1, 3, 2)
        plt.plot(val_perplexities)
        plt.title('Validation Perplexity')
        plt.xlabel('Evaluation Step')
        plt.ylabel('Perplexity')
        plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(learning_rates)
    plt.title('Learning Rate Schedule')
    plt.xlabel('Step')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('luxun_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Training complete! Model and results saved.")
    print(f"📁 Checkpoints saved to: {checkpoint_dirs}")
    print("🎨 Training plots saved as 'luxun_training_results.png'")

if __name__ == "__main__":
    main()
