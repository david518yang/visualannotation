#Loads a pretrained model and its vocabulary, and evaluates its performance based on images and annotations from a given folder.

import argparse
import torch
from tqdm import tqdm
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from model import EncoderCNN, CaptionTransformer, ImageCaptioningModel
from data_utils import Vocabulary, get_transforms
from torchvision.datasets import CocoCaptions
from torch.utils.data import DataLoader
from huggingface_hub import hf_hub_download

#Calculates the BLEU and CIDEr score of a given model
def evaluate_model(model_path, vocab_path, coco_img_folder, coco_ann_file, num_samples):
    vocab = Vocabulary.load(vocab_path)
    encoder = EncoderCNN(embed_size=512)
    decoder = CaptionTransformer(vocab_size=len(vocab))
    model = ImageCaptioningModel(encoder, decoder)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    transform = get_transforms(split="val")
    dataset = CocoCaptions(root=coco_img_folder, annFile=coco_ann_file, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    references = {}
    hypotheses = {}
    for i, (image, captions) in enumerate(tqdm(dataloader, total=min(num_samples, len(dataloader)), desc="Generating Captions")):
        if i >= num_samples:
            break
        with torch.no_grad():
            output = model.generate(image, vocab, max_len=20, beam_size=3)
            predicted_caption = ' '.join([t for t in output if t not in {"<SOS>", "<EOS>", "<PAD>", "<UNK>"}])
        image_id = dataset.ids[i]
        references[image_id] = [caption for caption in captions[0]]
        hypotheses[image_id] = [predicted_caption]
    bleu_scorer = Bleu(4)
    cider_scorer = Cider()
    bleu_scores, _ = bleu_scorer.compute_score(references, hypotheses)
    cider_score, _ = cider_scorer.compute_score(references, hypotheses)
    print("BLEU-1: {:.4f}".format(bleu_scores[0]))
    print("BLEU-2: {:.4f}".format(bleu_scores[1]))
    print("BLEU-3: {:.4f}".format(bleu_scores[2]))
    print("BLEU-4: {:.4f}".format(bleu_scores[3]))
    print("CIDEr: {:.4f}".format(cider_score))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a pretrained image captioning model.")
    parser.add_argument("--model_path", type=str, default=hf_hub_download(repo_id="NLPCaptioningProject/ImageCaptioningModel", filename="caption_model.pt"), help="Path to the pretrained model.")
    parser.add_argument("--vocab_path", type=str, default=hf_hub_download(repo_id="NLPCaptioningProject/ImageCaptioningModel", filename="vocab.pkl"), help="Path to the vocabulary file.")
    parser.add_argument("--coco_img_folder", type=str, required=True, help="Path to the COCO image folder.")
    parser.add_argument("--coco_ann_file", type=str, required=True, help="Path to the COCO annotation file.")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of data points to evaluate.")
    args = parser.parse_args()

    evaluate_model(args.model_path, args.vocab_path, args.coco_img_folder, args.coco_ann_file, args.num_samples)
