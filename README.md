# 🏥 Lung & Colon Cancer Classification UI

A user-friendly web interface for classifying medical histopathology images using a VGG16-based deep learning model. This tool can distinguish between different types of lung and colon cancer as well as benign tissue.

## 🎯 Features

- **Easy-to-use Web Interface**: Upload images and get instant predictions
- **Multiple Class Support**: Classifies 5 different tissue types:
  - Colon Adenocarcinoma (Cancerous)
  - Colon Benign Tissue (Non-cancerous)
  - Lung Adenocarcinoma (Cancerous)
  - Lung Benign Tissue (Non-cancerous)
  - Lung Squamous Cell Carcinoma (Cancerous)
- **Confidence Visualization**: Color-coded confidence bars for each prediction
- **Medical Interpretation**: Clear indicators for cancerous vs. benign tissue
- **Responsive Design**: Works on desktop and mobile devices

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- The trained model file: `lung_colon_cancer_model.h5`

### Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Place your model file**:
   - Put `lung_colon_cancer_model.h5` in the same directory as `app.py`
   - Or update the model path in the code if it's located elsewhere

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```

5. **Open your browser**:
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't open automatically, copy the URL from the terminal

## 📱 How to Use

1. **Upload an Image**:
   - Click "Browse files" or drag and drop an image
   - Supported formats: PNG, JPG, JPEG, TIFF, BMP
   - Recommended: Histopathology images, 224x224 pixels or larger

2. **View Results**:
   - The AI will analyze your image and show predictions
   - Top prediction is highlighted with confidence percentage
   - All 5 classes are shown with confidence bars
   - Cancerous vs. benign tissue is clearly marked

3. **Interpret Results**:
   - **High Confidence (>80%)**: Green - Very reliable prediction
   - **Medium Confidence (60-80%)**: Yellow - Moderately reliable
   - **Low Confidence (<60%)**: Red - Less reliable, consider retesting

## 🏗️ Project Structure

```
├── app.py                    # Main Streamlit application
├── p.py                     # Original model code
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── lung_colon_cancer_model.h5  # Trained model (you need to add this)
```

## 🔧 Technical Details

- **Framework**: Streamlit for the web interface
- **Model**: VGG16-based Convolutional Neural Network
- **Input Size**: 224x224 pixels
- **Preprocessing**: Image resizing and normalization
- **Output**: Probability scores for 5 tissue classes

## ⚠️ Important Disclaimers

- **For Research/Educational Use Only**: This tool is designed for educational and research purposes
- **Not for Medical Diagnosis**: Never use this tool for actual medical diagnosis
- **Consult Healthcare Professionals**: Always seek professional medical advice for health concerns
- **Model Limitations**: AI models may have biases and limitations

## 🛠️ Troubleshooting

### Common Issues

1. **Model not found error**:
   - Ensure `lung_colon_cancer_model.h5` is in the correct directory
   - Check the file path in the code if the model is elsewhere

2. **Import errors**:
   - Make sure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility

3. **Image upload issues**:
   - Ensure image format is supported (PNG, JPG, JPEG, TIFF, BMP)
   - Try with a smaller image file if upload fails

4. **Google Colab integration**:
   - If running in Colab, the app will automatically try to mount Google Drive
   - Make sure the model file is accessible in your Google Drive

### Performance Tips

- Use images that are close to 224x224 pixels for best results
- Ensure good image quality and contrast
- Avoid heavily compressed or low-resolution images

## 📊 Model Performance

The model was trained on medical histopathology images and can achieve high accuracy on similar test images. However, performance may vary depending on:

- Image quality and resolution
- Tissue preparation and staining
- Image acquisition conditions
- Similarity to training data

## 🤝 Contributing

Feel free to contribute to this project by:
- Reporting bugs or issues
- Suggesting new features
- Improving the user interface
- Adding more comprehensive documentation

## 📄 License

This project is for educational and research purposes. Please ensure compliance with medical device regulations if used in clinical settings.

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the error messages in the terminal
3. Ensure all dependencies are correctly installed
4. Verify the model file is accessible

---

**Remember**: This tool is for educational purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.

