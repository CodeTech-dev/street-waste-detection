The dataset is not committed to this repository because it is large (about 3 GB). Download it with one of the options below.

## TACO (Trash Annotations in Context)
- 1,500 images and 4,784 annotated objects in 60 categories
- COCO JSON annotations with segmentation masks

## Option 1: Kaggle (the copy used in this project)
https://www.kaggle.com/datasets/kneroma/tacotrashdataset

```bash
uvx kaggle datasets download -d kneroma/tacotrashdataset -p data/taco --unzip
```

## Option 2: Official repository

```bash
git clone https://github.com/pedropro/TACO.git
cd TACO
pip install -r requirements.txt
python download.py
```

The images are hosted on Flickr, so the download can take a while. The folder layout or contents may differ from the Kaggle copy.

## Expected layout
The image paths in the JSON file are relative to the folder that contains it. Set the dataset path in the first cells of `prepare.ipynb` to match where you saved it.Expected object counts after mapping: rigid_plastic 1,251; plastic_bags_films 850; metal 551; glass 254; paper_cardboard 497; other 714.

## Licence and citation
The TACO annotations are published as CC BY 4.0. Each image comes from Flickr and may carry its own licence, so check before redistributing images.

Proença, P. F. and Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.* https://arxiv.org/abs/2003.06975
