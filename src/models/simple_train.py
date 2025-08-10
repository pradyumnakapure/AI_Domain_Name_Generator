#!/usr/bin/env python3
"""
Simplified training script for domain name generator
"""

import json
import torch
import logging
from pathlib import Path
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path: str = "configs/config.yaml"):
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_dataset(dataset_path: str):
    """Load and prepare dataset."""
    logger.info(f"Loading dataset from {dataset_path}")
    
    with open(dataset_path, 'r') as f:
        data = json.load(f)
    
    # Create simple training examples
    training_examples = []
    for item in data:
        if item.get("category") == "edge_case" and item.get("edge_case_type") == "inappropriate_content":
            continue
            
        # Create simple prompt-completion format
        prompt = f"Business: {item['business_description']}\nDomain:"
        completion = f" {item['domain_name']}" if item['domain_name'] else " [BLOCKED]"
        
        training_examples.append({
            "text": prompt + completion
        })
    
    logger.info(f"Created {len(training_examples)} training examples")
    return Dataset.from_list(training_examples)

def main():
    """Main training function."""
    config = load_config()
    
    # Load datasets
    train_dataset = load_dataset("data/processed/synthetic_dataset_train.json")
    val_dataset = load_dataset("data/processed/synthetic_dataset_val.json")
    
    # Setup tokenizer
    model_name = config["models"]["base_model"]["name"]
    logger.info(f"Loading tokenizer for {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Setup model (without quantization for simplicity)
    logger.info(f"Loading model {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # Tokenize datasets
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=config["models"]["base_model"]["max_length"],
            return_tensors="pt"
        )
    
    logger.info("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    # Setup training arguments
    training_config = config["models"]["training"]
    training_args = TrainingArguments(
        output_dir="data/models/baseline",
        num_train_epochs=1,  # Reduced for testing
        per_device_train_batch_size=2,  # Reduced for testing
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=50,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        push_to_hub=False,
        save_strategy="steps",
        prediction_loss_only=True,
        dataloader_num_workers=0,
        report_to=[],  # Disable MLflow
    )
    
    # Setup data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Setup trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Start training
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    logger.info("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained("data/models/baseline")
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()
