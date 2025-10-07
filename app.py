import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import os

# Page configuration
st.set_page_config(
    page_title="Lung & Colon Cancer Classification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-bar {
        background-color: #e0e0e0;
        border-radius: 10px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .confidence-fill {
        height: 30px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
    }
    .upload-section {
        border: 2px dashed #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    try:
        # Try to load from local path first
        model_path = 'lung_colon_cancer_model.h5'
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            return model, "Local model loaded successfully"
        
        # If not found locally, try Google Drive path (for Colab)
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            model_path = '/content/drive/MyDrive/Colab Notebooks/lung_colon_cancer_model.h5'
            model = tf.keras.models.load_model(model_path)
            return model, "Google Drive model loaded successfully"
        except ImportError:
            # google.colab not available in local environment
            return None, "Model file not found. Please ensure 'lung_colon_cancer_model.h5' is in the same directory as this app."
        except Exception:
            return None, "Model file not found. Please ensure 'lung_colon_cancer_model.h5' is in the same directory as this app."
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

def preprocess_image(image):
    """Preprocess the uploaded image for prediction"""
    # Resize image to 224x224 (required by the model)
    img = image.resize((224, 224))
    
    # Convert to array and normalize
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    return img_array

def predict_image(model, image_array):
    """Make prediction on the preprocessed image"""
    predictions = model.predict(image_array)[0]
    
    # Define class labels
    class_labels = [
        'Colon Adenocarcinoma', 
        'Colon Benign Tissue', 
        'Lung Adenocarcinoma', 
        'Lung Benign Tissue', 
        'Lung Squamous Cell Carcinoma'
    ]
    
    # Create prediction dictionary
    predicted_probabilities = {label: float(prob) for label, prob in zip(class_labels, predictions)}
    
    return predicted_probabilities

def get_prediction_color(confidence):
    """Get color based on confidence level"""
    if confidence > 0.8:
        return "#28a745"  # Green for high confidence
    elif confidence > 0.6:
        return "#ffc107"  # Yellow for medium confidence
    else:
        return "#dc3545"  # Red for low confidence

def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Lung & Colon Cancer Classification</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📋 About This Tool")
        st.markdown("""
        This AI-powered tool can classify medical images into:
        - **Colon Adenocarcinoma** (Cancerous)
        - **Colon Benign Tissue** (Non-cancerous)
        - **Lung Adenocarcinoma** (Cancerous)
        - **Lung Benign Tissue** (Non-cancerous)
        - **Lung Squamous Cell Carcinoma** (Cancerous)
        
        **⚠️ Important:** This tool is for research/educational purposes only and should not replace professional medical diagnosis.
        """)
        
        st.header("🔧 Model Information")
        st.info("Model: VGG16-based CNN\nTrained on: Medical histopathology images\nInput size: 224x224 pixels")
    
    # Load model
    with st.spinner("Loading AI model..."):
        model, load_message = load_model()
    
    if model is None:
        st.error(load_message)
        st.stop()
    else:
        st.success(load_message)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a medical image file",
            type=['png', 'jpg', 'jpeg', 'tiff', 'bmp'],
            help="Upload a histopathology image for classification"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Show image info
            st.info(f"**Image Details:**\n- Format: {image.format}\n- Size: {image.size}\n- Mode: {image.mode}")
    
    with col2:
        st.header("🔍 Prediction Results")
        
        if uploaded_file is not None:
            # Preprocess and predict
            with st.spinner("Analyzing image..."):
                image_array = preprocess_image(image)
                predictions = predict_image(model, image_array)
            
            # Get top prediction
            top_prediction = max(predictions.items(), key=lambda x: x[1])
            top_class, top_confidence = top_prediction
            
            # Display top prediction
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown(f"### 🎯 **Predicted Class:** {top_class}")
            st.markdown(f"### 📊 **Confidence:** {top_confidence:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Confidence interpretation
            if top_confidence > 0.8:
                st.success("✅ High confidence prediction")
            elif top_confidence > 0.6:
                st.warning("⚠️ Medium confidence prediction")
            else:
                st.error("❌ Low confidence prediction")
            
            # Detailed results
            st.subheader("📈 Detailed Results")
            
            # Sort predictions by confidence
            sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
            
            for i, (class_name, confidence) in enumerate(sorted_predictions):
                # Determine if it's cancerous or benign
                is_cancerous = "adenocarcinoma" in class_name.lower() or "squamous" in class_name.lower()
                cancer_indicator = "🔴 Cancerous" if is_cancerous else "🟢 Benign"
                
                # Create confidence bar
                color = get_prediction_color(confidence)
                
                st.markdown(f"""
                <div class="confidence-bar">
                    <div class="confidence-fill" style="background-color: {color}; width: {confidence*100}%;">
                        {class_name} - {confidence:.1%} {cancer_indicator}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Interpretation guide
            st.subheader("📖 Interpretation Guide")
            st.markdown("""
            - **Adenocarcinoma**: A type of cancer that starts in glandular cells
            - **Squamous Cell Carcinoma**: A type of cancer that starts in squamous cells
            - **Benign Tissue**: Non-cancerous, healthy tissue
            - **Confidence > 80%**: High reliability
            - **Confidence 60-80%**: Medium reliability
            - **Confidence < 60%**: Low reliability
            """)
            
        else:
            st.info("👆 Please upload an image to get predictions")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🏥 Medical AI Classification Tool | For Research & Educational Purposes Only</p>
        <p><strong>⚠️ Disclaimer:</strong> This tool should not be used for actual medical diagnosis. Always consult with qualified healthcare professionals.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
