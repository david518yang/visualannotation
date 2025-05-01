import argparse
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import os
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from model import EncoderCNN, CaptionTransformer, ImageCaptioningModel
from data_utils import Vocabulary, get_transforms

def load_images_from_folder(folder_path):
    """Load all images from a folder."""
    images = []
    image_paths = []
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    
    for filename in os.listdir(folder_path):
        if any(filename.lower().endswith(ext) for ext in valid_extensions):
            try:
                img_path = os.path.join(folder_path, filename)
                img = Image.open(img_path).convert('RGB')
                images.append(img)
                image_paths.append(filename)
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
                
    return images, image_paths

def main():
    parser = argparse.ArgumentParser(description="Generate Image Captions for Custom Images")
    
    # model and data paths
    parser.add_argument("--model_path", type=str, required=True, 
                        help="Path to trained model")
    parser.add_argument("--vocab_path", type=str, default="vocab.pkl",
                        help="Path to vocabulary file")
    parser.add_argument("--img_folder", type=str, default="img",
                        help="Path to folder containing images to caption")
    
    # Generation parameters
    parser.add_argument("--beam_size", type=int, default=5,
                        help="Beam size for beam search")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--output", type=str, default="predictions.png",
                        help="Path to save output image")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU usage")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        vocab = Vocabulary.load(args.vocab_path)
        print(f"Loaded vocabulary with {len(vocab)} tokens")
    except Exception as e:
        print(f"Error loading vocabulary: {e}")
        return
    
    encoder = EncoderCNN(embed_size=512)
    decoder = CaptionTransformer(vocab_size=len(vocab))
    model = ImageCaptioningModel(encoder, decoder)
    
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model = model.to(device)
        model.eval()
        print(f"Model loaded from {args.model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    model_transform = get_transforms(split="val")
    
    print(f"Loading images from {args.img_folder}...")
    images, image_names = load_images_from_folder(args.img_folder)
    
    if not images:
        print(f"No valid images found in {args.img_folder}")
        return
        
    print(f"Found {len(images)} images")
    
    n_images = len(images)
    cols = min(3, n_images)
    rows = (n_images + cols - 1) // cols
    
    fig = plt.figure(figsize=(5*cols, 5*rows))
    gs = gridspec.GridSpec(rows, cols, figure=fig)
    
    print("Generating captions...")
    for i, (img, img_name) in enumerate(tqdm(zip(images, image_names), total=len(images))):
        row, col = i // cols, i % cols
        ax = fig.add_subplot(gs[row, col])
        
        model_input = model_transform(img).unsqueeze(0).to(device)
        
        tokens = model.generate(
            model_input, 
            vocab, 
            max_len=30, 
            beam_size=args.beam_size,
            temperature=args.temperature
        )
        caption = ' '.join([t for t in tokens if t not in {"<SOS>", "<EOS>", "<PAD>", "<UNK>"}])
        
        ax.imshow(img)
        ax.set_title(f"File: {img_name}\nCaption: {caption}", fontsize=9)
        ax.axis('off')
        
    plt.tight_layout()
    
    plt.savefig(args.output, bbox_inches='tight', dpi=200)
    print(f"Output saved to {args.output}")

if __name__ == "__main__":
    main()
