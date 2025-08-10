#!/usr/bin/env python3
"""
GPU-Optimized Training Script for Domain Name Generator

This script trains a fine-tuned model for domain name generation with GPU support.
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
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_gpu():
    """Check GPU availability and setup."""
    if torch.cuda.is_available():
        logger.info(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        logger.info(f"✅ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return True
    else:
        logger.info("⚠️  No GPU available, using CPU")
        return False

def load_config(config_path: str = "configs/config.yaml"):
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_dataset(dataset_path: str):
    """Load and prepare dataset."""
    logger.info(f"Loading dataset from {dataset_path}")
    
    with open(dataset_path, 'r') as f:
        data = json.load(f)
    
    # Create training examples
    training_examples = []
    for item in data:
        if item.get("category") == "edge_case" and item.get("edge_case_type") == "inappropriate_content":
            continue
            
        # Create prompt-completion format
        prompt = f"Business: {item['business_description']}\nDomain:"
        completion = f" {item['domain_name']}" if item['domain_name'] else " [BLOCKED]"
        
        training_examples.append({
            "text": prompt + completion
        })
    
    logger.info(f"Created {len(training_examples)} training examples")
    return Dataset.from_list(training_examples)

def main():
    """Main training function."""
    # Check GPU
    gpu_available = check_gpu()
    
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
    
    # Setup model
    logger.info(f"Loading model {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if gpu_available else torch.float32,
        trust_remote_code=True
    )
    
    # Move model to GPU if available
    if gpu_available:
        model = model.cuda()
        logger.info("✅ Model moved to GPU")
    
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
    
    # Optimize training parameters based on GPU availability
    if gpu_available:
        batch_size = 4
        gradient_accumulation_steps = 4
        num_epochs = 3
        eval_steps = 100
        save_steps = 500
    else:
        batch_size = 2
        gradient_accumulation_steps = 8
        num_epochs = 2
        eval_steps = 200
        save_steps = 1000
    
    # Setup training arguments
    training_args = TrainingArguments(
        output_dir="data/models/baseline",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=100,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_pin_memory=gpu_available,
        remove_unused_columns=False,
        push_to_hub=False,
        save_strategy="steps",
        prediction_loss_only=True,
        dataloader_num_workers=0,
        report_to=[],  # Disable MLflow
        fp16=gpu_available,  # Enable mixed precision on GPU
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
    logger.info("🚀 Starting training...")
    logger.info(f"📊 Training on {'GPU' if gpu_available else 'CPU'}")
    logger.info(f"📈 Batch size: {batch_size}")
    logger.info(f"📈 Epochs: {num_epochs}")
    logger.info(f"📈 Gradient accumulation steps: {gradient_accumulation_steps}")
    
    trainer.train()
    
    # Save model
    logger.info("💾 Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained("data/models/baseline")
    
    # Evaluate final model
    logger.info("📊 Evaluating final model...")
    eval_results = trainer.evaluate()
    logger.info(f"📊 Final evaluation results: {eval_results}")
    
    logger.info("✅ Training completed successfully!")

if __name__ == "__main__":
    main()
