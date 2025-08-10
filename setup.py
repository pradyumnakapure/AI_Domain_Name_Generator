#!/usr/bin/env python3
"""
Setup script for Domain Name Generator

This script provides easy installation and running of the domain name generator project.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import yaml
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        "torch", "transformers", "fastapi", "uvicorn", "pandas", "numpy",
        "matplotlib", "seaborn", "tqdm", "yaml", "pytest"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing packages: {', '.join(missing_packages)}")
        logger.info("Run: pip install -r requirements.txt")
        return False
    
    logger.info("All dependencies are installed!")
    return True


def create_directories():
    """Create necessary directories."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/models",
        "logs",
        "notebooks",
        "docs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def generate_dataset():
    """Generate the synthetic dataset."""
    logger.info("Generating synthetic dataset...")
    
    try:
        from src.data.generate_dataset import SyntheticDatasetGenerator
        
        generator = SyntheticDatasetGenerator()
        generator.generate_dataset()
        
        logger.info("Dataset generation completed!")
        return True
    except Exception as e:
        logger.error(f"Error generating dataset: {e}")
        return False


def train_model():
    """Train the baseline model."""
    logger.info("Training baseline model...")
    
    try:
        from src.models.train_baseline import DomainNameTrainer
        
        trainer = DomainNameTrainer()
        trainer.train()
        
        logger.info("Model training completed!")
        return True
    except Exception as e:
        logger.error(f"Error training model: {e}")
        return False


def run_evaluation():
    """Run the evaluation framework."""
    logger.info("Running evaluation framework...")
    
    try:
        from src.evaluation.llm_judge import LLMJudgeEvaluator
        
        evaluator = LLMJudgeEvaluator()
        
        # Example evaluation
        business_description = "organic coffee shop in downtown area"
        domain_names = [
            "organicbeanscafe.com",
            "downtowncoffee.org", 
            "freshbreworganic.net"
        ]
        
        results = evaluator.evaluate_batch(business_description, domain_names)
        evaluator.save_evaluation_results({"evaluations": results}, "data/evaluation_results.json")
        
        logger.info("Evaluation completed!")
        return True
    except Exception as e:
        logger.error(f"Error running evaluation: {e}")
        return False


def run_edge_case_discovery():
    """Run edge case discovery."""
    logger.info("Running edge case discovery...")
    
    try:
        from src.evaluation.edge_case_discovery import EdgeCaseDiscoverer
        
        discoverer = EdgeCaseDiscoverer()
        edge_cases = discoverer.generate_edge_cases()
        discoverer.save_edge_cases(edge_cases, "data/edge_cases.json")
        
        logger.info("Edge case discovery completed!")
        return True
    except Exception as e:
        logger.error(f"Error running edge case discovery: {e}")
        return False


def start_api():
    """Start the API server."""
    logger.info("Starting API server...")
    
    try:
        import uvicorn
        from src.api.app import app
        
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            reload=True
        )
    except Exception as e:
        logger.error(f"Error starting API: {e}")
        return False

def start_frontend():
    """Start the frontend server."""
    logger.info("🚀 Starting frontend server...")
    try:
        subprocess.run([sys.executable, "serve_frontend.py"], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to start frontend: {e}")
    except KeyboardInterrupt:
        logger.info("🛑 Frontend server stopped")

def run_experiments():
    """Run the experiments script."""
    logger.info("🧪 Running experiments...")
    try:
        subprocess.run([sys.executable, "run_experiments.py"], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to run experiments: {e}")
    except KeyboardInterrupt:
        logger.info("🛑 Experiments stopped")


def run_tests():
    """Run the test suite."""
    logger.info("Running tests...")
    
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("All tests passed!")
            return True
        else:
            logger.error(f"Tests failed: {result.stderr}")
            return False
    except Exception as e:
        logger.error(f"Error running tests: {e}")
        return False


def show_status():
    """Show project status."""
    logger.info("=== PROJECT STATUS ===")
    
    # Check files
    files_to_check = [
        "README.md",
        "requirements.txt", 
        "configs/config.yaml",
        "src/data/generate_dataset.py",
        "src/models/train_baseline.py",
        "src/evaluation/llm_judge.py",
        "src/evaluation/edge_case_discovery.py",
        "src/api/app.py",
        "docs/technical_report.md"
    ]
    
    for file_path in files_to_check:
        if Path(file_path).exists():
            logger.info(f"✅ {file_path}")
        else:
            logger.error(f"❌ {file_path}")
    
    # Check directories
    dirs_to_check = [
        "data/processed",
        "data/models", 
        "logs",
        "notebooks"
    ]
    
    for dir_path in dirs_to_check:
        if Path(dir_path).exists():
            logger.info(f"✅ {dir_path}/")
        else:
            logger.error(f"❌ {dir_path}/")
    
    # Check dataset
    dataset_path = "data/processed/synthetic_dataset.json"
    if Path(dataset_path).exists():
        with open(dataset_path, 'r') as f:
            data = yaml.safe_load(f)
        logger.info(f"✅ Dataset: {len(data)} examples")
    else:
        logger.error("❌ Dataset not found")
    
    # Check model
    model_path = "data/models/baseline"
    if Path(model_path).exists():
        logger.info("✅ Trained model found")
    else:
        logger.error("❌ Trained model not found")


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Domain Name Generator Setup")
    parser.add_argument("command", choices=[
        "install", "setup", "generate-data", "train", "evaluate",
        "edge-cases", "api", "frontend", "experiments", "test", "status", "all"
    ], help="Command to run")
    
    args = parser.parse_args()
    
    if args.command == "install":
        logger.info("Installing dependencies...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
    elif args.command == "setup":
        logger.info("Setting up project...")
        create_directories()
        check_dependencies()
        
    elif args.command == "generate-data":
        generate_dataset()
        
    elif args.command == "train":
        train_model()
        
    elif args.command == "evaluate":
        run_evaluation()
        
    elif args.command == "edge-cases":
        run_edge_case_discovery()
        
    elif args.command == "api":
        start_api()
        
    elif args.command == "frontend":
        start_frontend()
        
    elif args.command == "experiments":
        run_experiments()
        
    elif args.command == "test":
        run_tests()
        
    elif args.command == "status":
        show_status()
        
    elif args.command == "all":
        logger.info("Running complete setup...")
        create_directories()
        if check_dependencies():
            generate_dataset()
            train_model()
            run_evaluation()
            run_edge_case_discovery()
            run_tests()
            logger.info("Setup completed successfully!")
        else:
            logger.error("Setup failed due to missing dependencies")


if __name__ == "__main__":
    main()
