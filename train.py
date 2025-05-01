import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_utils import build_or_load_vocab, get_dataloaders
from model import EncoderCNN, CaptionTransformer, ImageCaptioningModel

def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch=0, epochs=1):
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    
    with tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True) as pbar:
        for images, captions in pbar:
            images = images.to(device, non_blocking=True)
            captions = captions.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=device.type=='cuda'):
                outputs = model(images, captions)
                
                targets = captions[:, 1:].t().contiguous().view(-1)
                
                loss = criterion(outputs.view(-1, outputs.shape[-1]), targets)
                
            scaler.scale(loss).backward()
            
            # clip gradients
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # optimizer step
            scaler.step(optimizer)
            scaler.update()
            
            # update metrics
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    """Validate model on validation set."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        with tqdm(loader, desc="Validation", leave=False) as pbar:
            for images, captions in pbar:
                images = images.to(device)
                captions = captions.to(device)
                
                with torch.amp.autocast('cuda', enabled=device.type=='cuda'):
                    # forward pass
                    outputs = model(images, captions)
                    
                    targets = captions[:, 1:].t().contiguous().view(-1)
                    
                    loss = criterion(outputs.view(-1, outputs.shape[-1]), targets)
                
                # update metrics
                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                
    return total_loss / len(loader)

def generate_sample(model, dataset, vocab, device):
    """Generate caption for a random sample from dataset."""
    idx = torch.randint(0, len(dataset), (1,)).item()
    image, _ = dataset[idx]
    
    image = image.unsqueeze(0).to(device)
    
    tokens = model.generate(image, vocab, max_len=20, beam_size=3)
    
    caption = ' '.join([t for t in tokens if t not in {"<SOS>", "<EOS>", "<PAD>", "<UNK>"}])
    
    return caption

def main():
    parser = argparse.ArgumentParser(description="Train Image Captioning Model")
    
    # data paths
    parser.add_argument("--train_imgs", type=str, default="coco_data/train2017",
                        help="Path to training images")
    parser.add_argument("--train_anns", type=str, default="coco_data/annotations/captions_train2017.json",
                        help="Path to training annotations")
    parser.add_argument("--val_imgs", type=str, default="coco_data/val2017",
                        help="Path to validation images")
    parser.add_argument("--val_anns", type=str, default="coco_data/annotations/captions_val2017.json",
                        help="Path to validation annotations")
    parser.add_argument("--vocab_path", type=str, default="vocab.pkl",
                        help="Path to vocabulary file")
    
    # training parameters
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--patience", type=int, default=3,
                        help="Patience for early stopping")
    parser.add_argument("--save_path", type=str, default="caption_model.pt",
                        help="Path to save model")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of dataloader workers")
    
    # model parameters
    parser.add_argument("--embed_size", type=int, default=512,
                        help="Embedding size")
    parser.add_argument("--unfreeze_layers", type=int, default=0,
                        help="Number of backbone layers to unfreeze")
    
    # debug
    parser.add_argument("--limit", type=int, default=None,
                        help="limit dataset size for debugging")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU usage")
    
    args = parser.parse_args()
    
    device = torch.device("cpu" if args.cpu else 
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    vocab = build_or_load_vocab(
        args.train_anns, 
        args.vocab_path
    )
    
    train_loader, val_loader = get_dataloaders(
        args.train_imgs, args.train_anns,
        args.val_imgs, args.val_anns,
        vocab, 
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit=args.limit
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    encoder = EncoderCNN(
        embed_size=args.embed_size,
        freeze_backbone=True,
        layers_to_unfreeze=args.unfreeze_layers
    )
    
    decoder = CaptionTransformer(
        vocab_size=len(vocab),
        d_model=args.embed_size
    )
    
    model = ImageCaptioningModel(encoder, decoder)
    model = model.to(device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi["<PAD>"])
    scaler = torch.amp.GradScaler(enabled=device.type=='cuda')
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, scaler, 
            device, epoch, args.epochs
        )
        
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f} - "
              f"Val Loss: {val_loss:.4f}")
        
        sample_caption = generate_sample(model, val_loader.dataset, vocab, device)
        print(f"Sample caption: {sample_caption}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            torch.save(model.state_dict(), args.save_path)
            print(f"Model saved to {args.save_path}")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epochs")
            
            if patience_counter >= args.patience:
                print("Early stopping triggered")
                break
    
    print("Training completed")
    print(f"Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
