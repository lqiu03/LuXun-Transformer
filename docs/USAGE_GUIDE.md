# Lu Xun Transformer Usage Guide

## Quick Start

### Google Colab (Recommended)

1. **Setup GPU Runtime**
   ```
   Runtime → Change runtime type → Hardware accelerator → GPU
   ```

2. **Run the Complete Implementation**
   ```python
   # Copy the entire content from src/luxun_transformer.py
   # Paste into a single Colab cell and run
   ```

3. **Upload Your Dataset**
   - When prompted, upload your Lu Xun CSV file
   - Or use the built-in sample data for testing

### Local Installation

```bash
git clone https://github.com/lqiu03/luxun-transformer.git
cd luxun-transformer
pip install -r requirements.txt
python src/luxun_transformer.py
```

## Training Configuration

### Model Architecture
- **Layers**: 6 Transformer layers
- **Hidden Dimension**: 512
- **Attention Heads**: 8
- **Parameters**: ~19.6M (under 50M limit)
- **Vocabulary**: 410 Chinese characters

### Training Parameters
- **Learning Rate**: 5e-4 → 1e-5 (cosine schedule)
- **Batch Size**: 1 (with gradient accumulation of 32)
- **Training Steps**: 2,400+ steps
- **Epochs**: 100-150
- **Sequence Length**: 512 characters

## Dataset Format

Your CSV file should have these columns:
- `name`: Title of the work
- `type`: Genre (小说, 散文, etc.)
- `context`: Full text content

Example:
```csv
name,type,context
呐喊自序,序言,我在年青时候也曾经做过许多梦...
狂人日记,小说,某君昆仲，今隐其名，皆余昔日在中学时良友...
```

## Performance Expectations

### Training Milestones
- **Step 500**: Loss < 6.0, coherent character combinations
- **Step 1000**: Loss < 4.0, meaningful Chinese phrases
- **Step 2000**: Loss < 3.0, contextually appropriate text

### Final Metrics
- **Perplexity**: 80-200 (target range)
- **Training Time**: 30-60 minutes on Tesla T4
- **Generated Text**: Coherent Chinese in Lu Xun's style

## Text Generation

```python
# After training completes
generated = generate_text(model, tokenizer, "鲁迅", max_length=100)
print(generated)
```

## Checkpoint Recovery

The system automatically saves checkpoints every 50 steps:
- Local: `/content/checkpoints/`
- Google Drive: `/content/drive/MyDrive/luxun_checkpoints/`

If your session disconnects:
1. Reconnect to GPU runtime
2. Mount Google Drive
3. Rerun the code - it will automatically resume

## Troubleshooting

### Common Issues

**"No GPU available"**
- Go to Runtime → Change runtime type → GPU

**"Session disconnected"**
- Use the checkpoint recovery system
- Rerun the code to resume training

**"Out of memory"**
- The model is optimized for Tesla T4
- Reduce batch size if needed

**"Dataset not found"**
- Upload your CSV file when prompted
- Or use the built-in sample data

### Performance Tips

1. **Use Google Colab Pro** for longer sessions
2. **Enable background execution** to prevent disconnections
3. **Monitor GPU memory** usage during training
4. **Save checkpoints frequently** for long training runs

## Advanced Usage

### Custom Configuration

```python
config = {
    'vocab_size': 8000,
    'hidden_dim': 512,
    'num_layers': 6,
    'num_heads': 8,
    'learning_rate': 5e-4,
    'num_epochs': 100,
    # ... other parameters
}
```

### Custom Text Generation

```python
# Different generation strategies
generated = generate_text(
    model, tokenizer, 
    prompt="中国文学", 
    max_length=200,
    temperature=0.8  # Control randomness
)
```

### Evaluation

```python
# Calculate perplexity on test set
test_ppl = improved_evaluate_model(model, test_loader, device, tokenizer)
print(f"Test perplexity: {test_ppl:.2f}")
```

## Technical Details

### Sliding Window Approach
- Creates overlapping sequences from source texts
- Achieves 6.6x data multiplication
- Optimized stride length for Chinese characters

### Character-Level Tokenization
- Frequency-weighted vocabulary building
- Preserves classical Chinese elements
- 100% coverage of Lu Xun's vocabulary

### Tesla T4 Optimizations
- Mixed precision training
- TF32 acceleration
- Gradient checkpointing
- Memory-efficient implementation

## Citation

```bibtex
@misc{luxun-transformer-2025,
  title={Lu Xun Transformer: Character-Level Mandarin Language Model},
  author={Lucas Qiu},
  year={2025},
  url={https://github.com/lqiu03/luxun-transformer}
}
```
