import torch
import torch.nn as nn
import torchvision.models as models
import math

class EncoderCNN(nn.Module):
    def __init__(self, embed_size=512):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        # remove final pooling and fully connected layers
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.conv = nn.Conv2d(2048, embed_size, kernel_size=1)
        # freeze backbone layers
        for param in self.cnn_backbone.parameters():
            param.requires_grad = False

    def forward(self, images):
        feat_map = self.cnn_backbone(images)
        emb_map = self.conv(feat_map)
        B, D, H, W = emb_map.shape
        # flatten spatial dims and permute to [sequence, batch, embed_size]
        features = emb_map.view(B, D, H * W).permute(2, 0, 1)
        return features

class CaptionTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 dim_feedforward=2048, dropout=0.1, max_seq_length=100):
        super().__init__()
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(max_seq_length, 1, d_model))
        decoder_layer = nn.TransformerDecoderLayer(d_model, num_heads, dim_feedforward, dropout)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_sequence, img_memory):
        seq_len, batch_size = tgt_sequence.shape
        tgt_emb = self.token_emb(tgt_sequence) * math.sqrt(self.d_model)
        tgt_emb = tgt_emb + self.pos_emb[:seq_len]
        tgt_mask = nn.Transformer().generate_square_subsequent_mask(seq_len).to(tgt_sequence.device)
        decoded = self.transformer_decoder(tgt_emb, img_memory, tgt_mask=tgt_mask)
        logits = self.output_proj(decoded)
        return logits

class ImageCaptioningModel(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, captions):
        img_features = self.encoder(images)    # [S, batch, embed_size]
        # remove last token (<EOS>) for decoder input
        tgt_input = captions[:, :-1].t()       # [T, batch]
        output_logits = self.decoder(tgt_input, img_features)
        return output_logits

if __name__ == '__main__':
    # Example instantiation (ensure `vocab` is defined or imported)
    from vocab import vocab  # adjust as needed
    encoder = EncoderCNN(embed_size=512)
    decoder = CaptionTransformer(vocab_size=len(vocab), d_model=512)
    model = ImageCaptioningModel(encoder, decoder)
    print(model)
