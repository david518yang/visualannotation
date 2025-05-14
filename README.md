# Image Captioning Using CNN and Transformers

This repository contains code for an NLP project that trains an image captioning model.

A hosted demo of this model can be found on [this HuggingFace Space](https://huggingface.co/spaces/davidyang5/VisualAnnotation)

## Installation

```bash
git clone https://github.com/LMU-CMSI-Korpusik/projects-david-lawrence
cd projects-david-lawrence
pip install -r requirements.txt
```

## Training

Install the COCO dataset from https://cocodataset.org/ and place into project folder.
Run train.py to create a model and vocab file.

## Demo

Run generate.py with the ```--use_hf_model``` flag to run the model hosted on huggingface on a directory of sample images

```bash
python generate.py --use_hf_model --sample_img_dir /img
```

## Evaluation

Run evaluate.py to receive the BLEU and CIDEr scores of the model. 
By default, the code will evaluate the model in https://huggingface.co/Law47/ImageCaptioningModel/, but the path can be changed to the model you have stored locally.
Alternatively, run generate.py to create an image called predictions.png where the generated captions can be evaluated by a human.
