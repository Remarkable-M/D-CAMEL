# D-CAMEL

Official PyTorch implementation of the paper **"Hierarchical Distillation for Enhanced Fine-grained Multimodal Sentiment Analysis"**.

D-CAMEL combines a Cross-Agent Mamba-Enhanced Learning (CAMEL) backbone with a two-stage hierarchical distillation strategy for fine-grained multimodal sentiment analysis.

## Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

## Datasets

We conduct experiments on the **CMU-MOSI**, **CMU-MOSEI**, and **CH-SIMS** datasets.

The CMU-MOSI and CMU-MOSEI datasets and preprocessing tools are available through the [CMU-Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK).

The CH-SIMS dataset is available on its [official website](https://thuiar.github.io/sims.github.io/chsims).

The pre-trained [English BERT](https://huggingface.co/google-bert/bert-base-uncased) and [Chinese BERT](https://huggingface.co/google-bert/bert-base-chinese) models are available on Hugging Face.

The preprocessed datasets and trained model weights are available [here](https://drive.google.com/drive/folders/1KeE1tZNS0LIM-E9bG144faSKmcjSAdFy?usp=drive_link).

## Training

D-CAMEL follows a two-stage training procedure consisting of binary teacher training and distilled regression student training.

### Train the Binary Teacher

```bash
python Binary_train.py \
  --epochs 100 \
  --batch-size 256 \
  --binary-setting negative_nonnegative \
  --output weights/teacher.pt
```

### Train the Regression Student

Train the binary teacher first, or place a compatible teacher checkpoint at `weights/teacher.pt`.

```bash
python Regression_train.py \
  --teacher-weights weights/teacher.pt \
  --epochs 100 \
  --batch-size 256 \
  --alpha 0.7 \
  --output weights/student.pt
```

