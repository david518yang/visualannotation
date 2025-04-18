import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import pickle
import os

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

# Import your model architecture
from model import EncoderCNN, CaptionTransformer, ImageCaptioningModel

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
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# Define a caption generation function
def generate_caption(model, image, vocab, max_len=20):
    """
    Generates a caption for a single image using the trained image captioning model.
    
    Args:
        model (nn.Module): The trained image captioning model.
        image (Tensor): The input image tensor of shape [1, 3, H, W].
        vocab (Vocabulary): Vocabulary object containing stoi and itos mappings.
        max_len (int): Maximum number of tokens to generate.
        
    Returns:
        List[str]: The generated caption as a list of word tokens, including <SOS> and <EOS>.
    """
    model.eval()
    with torch.no_grad():
        # prepare image
        img_features = model.encoder(image)
        tokens = [vocab.stoi["<SOS>"]]
        for _ in range(max_len):
            # prepare current sequence
            tgt_seq = torch.tensor(tokens).unsqueeze(1).to(device)
            output_logits = model.decoder(tgt_seq, img_features)
            next_token_logits = output_logits[-1, 0, :]
            next_token = next_token_logits.argmax().item()
            tokens.append(next_token)
            if next_token == vocab.stoi["<EOS>"]:
                break
    model.train()
    caption_words = [vocab.itos[token] for token in tokens]
    return caption_words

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

# Streamlit UI
st.title("🎨 Image Captioning Demo")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("\nGenerating caption...")
    try:
        caption = caption_image(image)
        st.success(f"**Caption:** {caption}")
    except Exception as e:
        st.error(f"Error generating caption: {e}")

st.markdown("---")
st.write("**Usage:**\n1. Place `caption_model.pth` and `vocab.pkl` in this folder.\n2. Upload an image to generate a caption.")
