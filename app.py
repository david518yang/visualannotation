import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import pickle
import os
import numpy as np
import matplotlib.pyplot as plt

# Set device: try MPS on M1 Macs, else CPU
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Import Vocabulary class first to make it available for unpickling
from vocab import Vocabulary

# Load vocabulary
vocab_path = "vocab.pkl"
if not os.path.exists(vocab_path):
    st.error(f"Vocabulary file not found at {vocab_path}. Please save your vocab with pickle.")
    st.stop()
with open(vocab_path, "rb") as f:
    vocab = pickle.load(f)

# Import your model architecture from the fixed file
from fixed_model import EncoderCNN, CaptionTransformer, ImageCaptioningModel, generate_caption

# Initialize and load the model
encoder = EncoderCNN(embed_size=512)
decoder = CaptionTransformer(vocab_size=len(vocab), d_model=512)
model = ImageCaptioningModel(encoder, decoder)

model_path = "caption_model.pth"
if not os.path.exists(model_path):
    st.error(f"Model file not found at {model_path}.")
    st.stop()
state = torch.load(model_path, map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

# Define image transform matching your training preprocessing
# Updated to match validation preprocessing from training
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    # Keep normalization if your model was trained with it, 
    # otherwise comment it out
    # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def caption_image(image: Image.Image):
    """
    Generate a caption for a PIL image.
    """
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        tokens = generate_caption(model, img_tensor, vocab, max_len=20)
    # Filter out special tokens
    caption = [t for t in tokens if t not in ['<SOS>', '<EOS>', '<PAD>']]
    return ' '.join(caption)

# Function to display tensor as image for debugging
def display_tensor_image(tensor):
    # Move tensor to CPU for visualization
    tensor = tensor.cpu()
    
    if tensor.shape[0] == 1:  # If batch size is 1
        tensor = tensor.squeeze(0)
    
    # Denormalize if needed
    if tensor.min() < 0:
        tensor = tensor * torch.tensor([0.229, 0.224, 0.225], device='cpu').view(3, 1, 1) + \
                 torch.tensor([0.485, 0.456, 0.406], device='cpu').view(3, 1, 1)
    
    # Convert to numpy and transpose
    img_np = tensor.detach().numpy().transpose(1, 2, 0)
    
    # Clip values to be in valid range [0, 1]
    img_np = np.clip(img_np, 0, 1)
    
    return img_np

# Streamlit UI
st.title("🎨 Image Captioning Demo")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Debug option
show_processed = st.checkbox("Show processed image")

if uploaded_file:
    original_image = Image.open(uploaded_file).convert("RGB")
    st.image(original_image, caption="Original Uploaded Image", use_column_width=True)
    
    # Process the image and optionally show it
    img_tensor = transform(original_image).unsqueeze(0).to(device)
    
    if show_processed:
        processed_img = display_tensor_image(img_tensor)
        st.image(processed_img, caption="Processed Image (as seen by model)", use_column_width=True)
    
    st.write("\nGenerating caption...")
    try:
        caption = caption_image(original_image)
        st.success(f"**Caption:** {caption}")
    except Exception as e:
        st.error(f"Error generating caption: {e}")

st.markdown("---")
st.write("**Usage:**\n1. Place `caption_model.pth` and `vocab.pkl` in this folder.\n2. Upload an image to generate a caption.")
