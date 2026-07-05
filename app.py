# app.py - Fashion-MNIST Version
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import pickle

# ---------- MODEL ARCHITECTURE ----------
class MyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(64, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ---------- FASHION CLASSES ----------
FASHION_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# ---------- EMOJI MAP ----------
FASHION_EMOJIS = {
    'T-shirt/top': '👕',
    'Trouser': '👖',
    'Pullover': '🧥',
    'Dress': '👗',
    'Coat': '🧥',
    'Sandal': '🩴',
    'Shirt': '👔',
    'Sneaker': '👟',
    'Bag': '👜',
    'Ankle boot': '👢'
}

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    model = MyCNN()
    state_dict = torch.load('mnist_model.pth', map_location=torch.device('cpu'), weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model

# ---------- PREPROCESS IMAGE ----------
def preprocess_image(image):
    if image.mode != 'L':
        image = image.convert('L')
    image = image.resize((28, 28))
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Auto-detect polarity: if background is bright (mean > 0.5),
    # assume it's a normal photo and invert. If background is already
    # dark (mean < 0.5), assume it's already Fashion-MNIST format.
    if img_array.mean() > 0.5:
        img_array = 1.0 - img_array
    
    img_tensor = torch.tensor(img_array).reshape(1, 1, 28, 28)
    return img_tensor

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="Fashion Recognizer", page_icon="👕")
st.title("👕 Fashion-MNIST Item Recognizer")
st.write("Upload an image of a fashion item (clothing, shoes, accessories)")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...", 
    type=['png', 'jpg', 'jpeg', 'bmp']
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(image, caption='Your Image', width=200)
    
    if st.button("🔮 Predict Fashion Item", type="primary"):
        with st.spinner("Analyzing your fashion item..."):
            model = load_model()
            tensor = preprocess_image(image)
            
            with torch.no_grad():
                outputs = model(tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted].item() * 100
            
            # Get class name
            class_name = FASHION_CLASSES[predicted]
            emoji = FASHION_EMOJIS.get(class_name, '🎯')
            
            st.balloons()
            
            # Display prediction
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Predicted Item", 
                    f"{emoji} {class_name}",
                    delta=f"{confidence:.1f}% confidence"
                )
            with col2:
                # Show confidence color
                if confidence > 80:
                    color = "green"
                elif confidence > 60:
                    color = "orange"
                else:
                    color = "red"
                st.metric("Confidence", f"{confidence:.1f}%")
            
            # Show probability chart
            st.subheader("📊 Probability Distribution")
            probs = probabilities[0].numpy() * 100
            
            import pandas as pd
            df = pd.DataFrame({
                'Category': FASHION_CLASSES,
                'Probability (%)': probs
            })
            
            # Color code the bars
            colors = ['#2ecc71' if i == predicted else '#bdc3c7' for i in range(10)]
            st.bar_chart(df.set_index('Category'))
            
            # Top 3 predictions
            st.subheader("🏆 Top 3 Predictions")
            top3 = torch.topk(probabilities[0], 3)
            for i in range(3):
                idx = top3.indices[i].item()
                class_name = FASHION_CLASSES[idx]
                prob = top3.values[i].item() * 100
                emoji = FASHION_EMOJIS.get(class_name, '')
                st.progress(prob/100, text=f"{emoji} {class_name}: {prob:.1f}%")
            
            # Show all classes
            with st.expander("📋 All 10 Fashion Categories"):
                for i, (cls, emoji) in enumerate(FASHION_EMOJIS.items()):
                    st.write(f"{i}. {emoji} {cls}")

# ---------- INSTRUCTIONS ----------
with st.expander("📖 How to Use"):
    st.markdown("""
    1. **Upload** an image of a fashion item
    2. **Click** the "Predict Fashion Item" button
    3. **See** the predicted category with confidence score
    
    **Examples of items:** 
    - 👕 T-shirt/top
    - 👖 Trouser
    - 👗 Dress
    - 👟 Sneaker
    - 👢 Ankle boot
    - 👜 Bag
    
    **Tips for best results:**
    - Use clear, centered images
    - Black & white or grayscale images work best
    - If you have a color image, it will be converted to grayscale
    """)

st.divider()
st.caption("🤖 Built with PyTorch + Streamlit | Fashion-MNIST Classifier")