# Finetuning LLaMA on commonsense reasoning tasks using OFT

## Setup
1. Install dependencies
```bash
conda create -n llm python=3.12
conda activate llm
pip install -r requirements.txt
```

## Datasets
1. Download the complete commonsense datasets from [here](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset) and download the commonsense 170k finetuning dataset from [here](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/commonsense_170k.json).

## Finetuning and Evaluation

### Finetuning
An example command could be:
```
CUDA_VISIBLE_DEVICES=0 python finetune.py --base_model 'yahma/llama-7b-hf' --output_dir "./llama-7b-qkv-128" --batch_size 16 --micro_batch_size 16 --num_epochs 3 --learning_rate 2e-4 --cutoff_len 256 --val_set_size 120 --eval_step 80 --save_step 80 --oft_block_size 128 --target_modules '["q_proj", "k_proj", "v_proj"]' 
```

### Evaluation
An example could be:
```
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset 'boolq' --base_model 'yahma/llama-7b-hf' --oft_weights 'llama-7b-qkv-128' --batch_size 1 --save_dir 'llama-7b-qkv-128_eval'
```