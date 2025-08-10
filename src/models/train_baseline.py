"""
Baseline Model Training for Domain Name Generator

This module trains a fine-tuned Llama-2-7b model for domain name generation
using LoRA and quantization for efficient training.
"""

import json
import os
import torch
import yaml
import mlflow
import mlflow.pytorch
from pathlib import Path
from typing import Dict, List, Optional
import logging
from datetime import datetime

import pandas as pd
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import Dataset
import bitsandbytes as bnb
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DomainNameTrainer:
    """Trainer for domain name generation model."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize the trainer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Setup MLflow
        mlflow.set_tracking_uri(self.config["experiments"]["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["experiments"]["mlflow"]["experiment_name"])
        
    def _load_dataset(self, dataset_path: str) -> Dataset:
        """Load and prepare the dataset for training."""
        logger.info(f"Loading dataset from {dataset_path}")
        
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Convert to pandas DataFrame for easier processing
        df = pd.DataFrame(data)
        
        # Create training examples
        training_examples = []
        for _, row in df.iterrows():
            if row["category"] == "edge_case" and row["edge_case_type"] == "inappropriate_content":
                # Skip inappropriate content for training
                continue
                
            # Create prompt-completion pairs
            prompt = f"Business: {row['business_description']}\nDomain:"
            completion = f" {row['domain_name']}" if row['domain_name'] else " [BLOCKED]"
            
            # Convert quality_score to float if it's a string
            quality_score = row["quality_score"]
            if isinstance(quality_score, str):
                try:
                    quality_score = float(quality_score)
                except (ValueError, TypeError):
                    quality_score = 3.0  # Default value
            
            training_examples.append({
                "text": prompt + completion,
                "business_description": row["business_description"],
                "domain_name": row["domain_name"],
                "category": row["category"],
                "complexity": row["complexity"],
                "quality_score": quality_score
            })
        
        logger.info(f"Created {len(training_examples)} training examples")
        return Dataset.from_list(training_examples)
    
    def _setup_tokenizer(self) -> AutoTokenizer:
        """Setup the tokenizer for the model."""
        model_name = self.config["models"]["base_model"]["name"]
        logger.info(f"Loading tokenizer for {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Set model max length
        tokenizer.model_max_length = self.config["models"]["base_model"]["max_length"]
        
        return tokenizer
    
    def _setup_model(self) -> AutoModelForCausalLM:
        """Setup the model with quantization and LoRA."""
        model_name = self.config["models"]["base_model"]["name"]
        logger.info(f"Loading model {model_name}")
        
        # Load model with quantization
        quantization_config = self.config["models"]["quantization"]
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_4bit=quantization_config["load_in_4bit"],
            bnb_4bit_compute_dtype=getattr(torch, quantization_config["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=quantization_config["bnb_4bit_use_double_quant"],
            bnb_4bit_quant_type=quantization_config["bnb_4bit_quant_type"],
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(model)
        
        # Setup LoRA
        lora_config = self.config["models"]["lora"]
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_config["r"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            target_modules=lora_config["target_modules"]
        )
        
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        
        return model
    
    def _tokenize_function(self, examples: Dict) -> Dict:
        """Tokenize the examples for training."""
        tokenizer = self.tokenizer
        
        # Tokenize the texts
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=self.config["models"]["base_model"]["max_length"],
            return_tensors="pt"
        )
        
        # Create labels (same as input_ids for causal language modeling)
        tokenized["labels"] = tokenized["input_ids"].clone()
        
        return tokenized
    
    def _compute_metrics(self, eval_pred) -> Dict:
        """Compute evaluation metrics."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=-1)
        
        # Calculate accuracy
        correct = (predictions == labels).sum()
        total = labels.size
        accuracy = correct / total if total > 0 else 0
        
        return {"accuracy": accuracy}
    
    def train(self, 
              train_dataset_path: str = "data/processed/synthetic_dataset_train.json",
              val_dataset_path: str = "data/processed/synthetic_dataset_val.json",
              output_dir: str = "data/models/baseline") -> None:
        """Train the baseline model."""
        logger.info("Starting baseline model training...")
        
        # Load datasets
        train_dataset = self._load_dataset(train_dataset_path)
        val_dataset = self._load_dataset(val_dataset_path)
        
        # Setup tokenizer and model
        self.tokenizer = self._setup_tokenizer()
        model = self._setup_model()
        
        # Tokenize datasets
        logger.info("Tokenizing datasets...")
        train_dataset = train_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        val_dataset = val_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=val_dataset.column_names
        )
        
        # Setup training arguments
        training_config = self.config["models"]["training"]
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=training_config["num_epochs"],
            per_device_train_batch_size=training_config["batch_size"],
            per_device_eval_batch_size=training_config["batch_size"],
            gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
            learning_rate=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
            warmup_steps=training_config["warmup_steps"],
            max_grad_norm=training_config["max_grad_norm"],
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=100,
            save_steps=500,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=["mlflow"],
            logging_dir=f"{output_dir}/logs",
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            push_to_hub=False,
            save_strategy="steps",
            prediction_loss_only=True,
            dataloader_num_workers=0,
        )
        
        # Setup data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Setup trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=self._compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Start training with MLflow tracking
        with mlflow.start_run(run_name=f"baseline_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log parameters
            mlflow.log_params({
                "model_name": self.config["models"]["base_model"]["name"],
                "num_epochs": training_config["num_epochs"],
                "learning_rate": training_config["learning_rate"],
                "batch_size": training_config["batch_size"],
                "lora_r": self.config["models"]["lora"]["r"],
                "lora_alpha": self.config["models"]["lora"]["lora_alpha"],
                "max_length": self.config["models"]["base_model"]["max_length"]
            })
            
            # Log dataset info
            mlflow.log_params({
                "train_examples": len(train_dataset),
                "val_examples": len(val_dataset)
            })
            
            logger.info("Starting training...")
            trainer.train()
            
            # Save model
            logger.info("Saving model...")
            trainer.save_model()
            self.tokenizer.save_pretrained(output_dir)
            
            # Log model artifacts
            mlflow.pytorch.log_model(model, "model")
            mlflow.log_artifact(output_dir)
            
            # Evaluate on validation set
            logger.info("Evaluating model...")
            eval_results = trainer.evaluate()
            mlflow.log_metrics(eval_results)
            
            logger.info(f"Training completed! Model saved to {output_dir}")
            logger.info(f"Final evaluation results: {eval_results}")
    
    def generate_domain_names(self, 
                             model_path: str,
                             business_description: str,
                             num_suggestions: int = 5) -> List[str]:
        """Generate domain name suggestions for a business description."""
        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Create prompt
        prompt = f"Business: {business_description}\nDomain:"
        
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                num_return_sequences=num_suggestions,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode outputs
        suggestions = []
        for output in outputs:
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            # Extract domain name from generated text
            domain_part = generated_text.split("Domain:")[-1].strip()
            if domain_part and domain_part != "[BLOCKED]":
                suggestions.append(domain_part)
        
        return suggestions[:num_suggestions]


def main():
    """Main function to train the baseline model."""
    trainer = DomainNameTrainer()
    trainer.train()


if __name__ == "__main__":
    main()
