# Environment Setup Instructions

## Quick Start

### Option 1: Using pip (Recommended)
```bash
# Create virtual environment
python -m venv fine-tuning-env
source fine-tuning-env/bin/activate  # On Windows: fine-tuning-env\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### Option 2: Using conda
```bash
# Create conda environment
conda env create -f environment.yml
conda activate fine-tuning-llm
```

## System Requirements

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended: RTX 3080 or better)
- **RAM**: Minimum 16GB, recommended 32GB
- **Storage**: At least 10GB free space for models and datasets

### Software Requirements
- **Python**: 3.9 or higher
- **CUDA**: 11.8 or compatible version
- **Operating System**: Linux, macOS, or Windows

## Installation Steps

### 1. Clone/Download the Project
```bash
# If using git
git clone <repository-url>
cd fine-tuning-project

# Or download and extract the project files
```

### 2. Set Up Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
```

## Running the Notebook

### 1. Start Jupyter
```bash
jupyter notebook FineTuning.ipynb
```

### 2. Execute Cells
- Run cells sequentially from top to bottom
- Ensure all dependencies are installed before running
- Monitor GPU memory usage during training

## Troubleshooting

### Common Issues

#### CUDA Out of Memory
```python
# Reduce batch size in training arguments
per_device_train_batch_size=2  # Instead of 4
per_device_eval_batch_size=2   # Instead of 4
```

#### Package Import Errors
```bash
# Reinstall specific packages
pip install --upgrade transformers datasets accelerate
```

#### NLTK Data Missing
```python
import nltk
nltk.download('punkt')
```

### Performance Optimization

#### For Limited GPU Memory
- Use smaller batch sizes
- Enable gradient checkpointing
- Use mixed precision training (fp16)

#### For Faster Training
- Use multiple GPUs with DataParallel
- Increase batch size if memory allows
- Use optimized CUDA kernels

## Environment Variables

Set these environment variables for optimal performance:

```bash
export CUDA_VISIBLE_DEVICES=0  # Use specific GPU
export TOKENIZERS_PARALLELISM=false  # Avoid tokenizer warnings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512  # Memory management
```

## Verification Checklist

- [ ] Python 3.9+ installed
- [ ] CUDA available and working
- [ ] All packages installed without errors
- [ ] GPU memory sufficient for training
- [ ] Dataset can be loaded successfully
- [ ] Model can be loaded and trained

## Support

If you encounter issues:
1. Check the troubleshooting section above
2. Verify your CUDA installation
3. Ensure sufficient GPU memory
4. Check package versions compatibility

For additional help, refer to:
- [Hugging Face Documentation](https://huggingface.co/docs)
- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)
- [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
