import json
import pickle
from collections import Counter
from nltk.tokenize import word_tokenize  # or your tokenizer import

class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}

    def tokenizer(self, text):
        return word_tokenize(text.lower())

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4  # starting index for new words
        for sentence in sentence_list:
            tokens = self.tokenizer(sentence)
            frequencies.update(tokens)
        
        for word, freq in frequencies.items():
            if freq >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenizer(text)
        return [self.stoi.get(token, self.stoi["<UNK>"]) for token in tokenized_text]

    def __len__(self):
        return len(self.itos)

# --- demo ---
vocab_demo = Vocabulary()
vocab_demo.build_vocabulary(["This is a test.", "Another test sentence."])
print("Vocabulary size (demo):", len(vocab_demo))

# --- build on full COCO ---
with open('coco_data/annotations/captions_train2017.json', 'r') as f:
    train_annotations = json.load(f)
all_train_captions = [ann['caption'] for ann in train_annotations['annotations']]

vocab = Vocabulary(freq_threshold=5)
vocab.build_vocabulary(all_train_captions)
print("Built vocabulary of size:", len(vocab))

# --- export to disk ---
with open('vocab.pkl', 'wb') as f:
    pickle.dump(vocab, f)
print("Saved vocabulary to vocab.pkl")
