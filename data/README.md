# Lu Xun Dataset Information

## Overview

This directory contains information about the Lu Xun literary dataset used to train the Mandarin language model.

## Dataset Structure

### Format
- **File Type**: CSV with UTF-8 encoding
- **Columns**:
  - `name`: Title of the literary work
  - `type`: Genre classification (小说, 散文, 杂文, etc.)
  - `context`: Complete text content

### Content Statistics
- **Total Works**: 301 complete texts
- **File Size**: ~1MB of Chinese text
- **Character Count**: 500,000+ Chinese characters
- **Unique Characters**: 410 characters (optimized vocabulary)

## Major Works Included

### Novels (小说)
- **呐喊** (Call to Arms) - Complete collection
- **彷徨** (Wandering) - Complete collection
- **故事新编** (Old Tales Retold) - Selected works

### Essays (散文)
- **朝花夕拾** (Dawn Blossoms Plucked at Dusk)
- **热风** (Hot Wind)
- **坟** (Graves)
- **而已集** (Just a Collection)

### Academic Works
- **中国小说史略** (A Brief History of Chinese Fiction)
- **汉文学史纲要** (Outline of Chinese Literature History)

## Text Characteristics

### Language Features
- Classical Chinese elements mixed with modern vernacular
- Early 20th century Chinese prose style
- Rich social commentary and cultural criticism
- Literary techniques including metaphor and symbolism

### Character Distribution
- **High-frequency**: 的, 了, 是, 在, 有, 我, 他, 不, 人, 都
- **Literary vocabulary**: Classical Chinese terms and expressions
- **Punctuation**: Traditional Chinese punctuation marks
- **Cultural references**: Historical and social context

## Usage Guidelines

### For Training
```python
# Load the dataset
df = pd.read_csv('luxun_dataset.csv')
texts = df['context'].dropna().astype(str).tolist()

# Character analysis
char_counter = Counter(''.join(texts))
print(f"Unique characters: {len(char_counter)}")
```

### Data Quality
- ✅ Complete works (no truncation)
- ✅ Proper Chinese character encoding
- ✅ Consistent formatting
- ✅ Preserved classical elements

## Ethical Considerations

### Cultural Context
- Lu Xun's works reflect early 20th century perspectives
- Contains historical and cultural references
- Generated text should be used responsibly
- Consider educational and research applications

### Copyright
- Lu Xun's works are in public domain in China
- Digital compilation may have separate considerations
- Research and educational use encouraged
- Verify copyright for commercial applications

## Technical Notes

### Preprocessing
1. UTF-8 encoding normalization
2. Whitespace standardization
3. Punctuation normalization
4. Quote mark standardization

### Tokenization Strategy
- Character-level tokenization
- Frequency-based vocabulary building
- Special tokens: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`
- 100% coverage of Lu Xun's vocabulary

## Getting the Dataset

The dataset is included with this repository for academic research. For the complete dataset:

1. **Research Use**: Dataset provided with repository
2. **Commercial Use**: Verify copyright permissions
3. **Educational Use**: Encouraged with proper citation

## Contact

For questions about the dataset:
- Open an issue on GitHub
- Contact repository maintainers
- Refer to Lu Xun scholarship sources

---

**Note**: This dataset represents a significant digitization effort to preserve Lu Xun's literary legacy for computational analysis and language modeling research.
