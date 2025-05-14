# Image Captioning Using CNN and Transformers

This repository contains code for an NLP project that trains an image captioning model.

## Installation

```bash
git clone https://github.com/LMU-CMSI-Korpusik/projects-david-lawrence
cd projects-david-lawrence
pip install -r requirements.txt
```

## Training

Install the COCO dataset from https://cocodataset.org/ and place into project folder.
Run train.py to create a model and vocab file.

## Evaluation

Run evaluate.py to receive the BLEU and CIDEr scores of the model. 
By default, the code will evaluate the model in https://huggingface.co/Law47/ImageCaptioningModel/tree/main, but the path can be changed if to the model you have stored locally.
Alternatively, run generate.py to create an image called predictions.png where the generated captions can be evaluated by a human.
