# LSTM Model Placeholder

This directory should contain the large LSTM model file:
- `my_lstm_deep_for_inference.pt` (664MB)

## How to get the model file:

### Option 1: Contact the repository maintainer
The large PyTorch LSTM model for job description generation is not included in this repository due to GitHub's file size limitations. Please contact the repository maintainer to obtain the model file.

### Option 2: Train your own model
You can train your own LSTM model using the provided code structure. The model should be saved as `my_lstm_deep_for_inference.pt` in this directory.

### Option 3: Use Git LFS (if available)
If the model was uploaded with Git LFS, you can download it using:
```bash
git lfs pull
```

## Model file requirements:
- Format: PyTorch checkpoint (.pt)
- Expected size: ~664MB
- Should contain: model state dict, vocabulary, and sentence transformer info
- Place the file in: `models/my_lstm_deep_for_inference.pt`

## Without the model file:
The application will still work for house price prediction, but the job description generation endpoint will return an error indicating the model is not available.