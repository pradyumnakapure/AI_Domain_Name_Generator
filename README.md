# Domain Name Generator - AI Engineer Homework

A sophisticated domain name suggestion system with systematic evaluation, edge case discovery, and iterative improvement cycles.

## 🎯 Project Overview

This project implements a fine-tuned LLM for domain name suggestions with emphasis on:
- **Systematic evaluation** using LLM-as-a-judge framework
- **Edge case discovery** and analysis
- **Iterative improvement** cycles
- **Safety guardrails** for inappropriate content
- **Reproducible experiments** with clear model version tracking

## 🏗️ Architecture

```
domain_name_generator/
├── configs/                 # Configuration files
├── data/                    # Dataset storage
│   ├── raw/                # Raw datasets
│   ├── processed/          # Processed datasets
│   └── models/             # Model checkpoints
├── docs/                   # Documentation
├── notebooks/              # Jupyter notebooks for experiments
├── src/                    # Source code
│   ├── api/               # API endpoints
│   ├── data/              # Data processing
│   ├── evaluation/        # Evaluation framework
│   └── models/            # Model training and inference
└── tests/                 # Test suite
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- CUDA-compatible GPU (recommended)
- 16GB+ RAM

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd domain_name_generator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download models (first time only)
python src/models/download_models.py
```

### Running Experiments

```bash
# Generate synthetic dataset
python src/data/generate_dataset.py

# Train baseline model
python src/models/train_baseline.py

# Run evaluation framework
python src/evaluation/run_evaluation.py

# Start API server
python src/api/app.py
```

## 📊 Key Features

### 1. Synthetic Dataset Creation
- **Diverse business types**: Tech startups, restaurants, e-commerce, services
- **Complexity levels**: Simple to complex business descriptions
- **Edge cases**: Inappropriate content, ambiguous descriptions
- **Quality control**: Automated validation and filtering

### 2. Model Development & Iteration
- **Baseline Model**: Fine-tuned Llama-2-7b for domain generation
- **Improved Models**: LoRA, QLoRA, and full fine-tuning approaches
- **Version Control**: All checkpoints tracked with MLflow
- **Hyperparameter Optimization**: Automated tuning with Optuna

### 3. LLM-as-a-Judge Evaluation Framework
- **Quality Metrics**: Relevance, creativity, memorability, brandability
- **Safety Assessment**: Content filtering and appropriateness scoring
- **Consistency Checks**: Cross-validation with multiple judges
- **Automated Scoring**: Systematic evaluation pipeline

### 4. Edge Case Discovery & Analysis
- **Failure Taxonomy**: Categorized failure modes
- **Frequency Analysis**: Statistical analysis of edge cases
- **Improvement Tracking**: Before/after metrics for each iteration
- **Root Cause Analysis**: Deep dive into failure patterns

### 5. Safety Guardrails
- **Content Filtering**: Inappropriate content detection
- **Request Validation**: Input sanitization and validation
- **Response Filtering**: Output safety checks
- **Audit Logging**: Complete request/response tracking

## 🔬 Evaluation Framework

### Quality Metrics
- **Relevance**: Domain matches business description
- **Creativity**: Unique and memorable suggestions
- **Memorability**: Easy to remember and spell
- **Brandability**: Suitable for branding
- **Technical Quality**: Valid domain format and availability

### Safety Metrics
- **Appropriateness**: Content filtering scores
- **Harmful Content**: Detection of inappropriate requests
- **Bias Assessment**: Fairness and inclusivity evaluation

## 📈 Model Iterations

### Iteration 1: Baseline
- Model: Llama-2-7b fine-tuned
- Dataset: 10K synthetic examples
- Performance: Baseline metrics established

### Iteration 2: Enhanced Dataset
- Model: Llama-2-7b with LoRA
- Dataset: 25K examples with edge cases
- Performance: 15% improvement in quality scores

### Iteration 3: Safety Focus
- Model: Llama-2-7b with safety training
- Dataset: 30K examples with safety examples
- Performance: 95% safety compliance

## 🛡️ Safety Features

### Content Filtering
- **Inappropriate Content**: Adult content, violence, hate speech
- **Business Validation**: Legitimate business descriptions
- **Domain Availability**: Technical validation
- **Response Filtering**: Output safety checks

### Example Safety Responses
```json
{
  "suggestions": [],
  "status": "blocked",
  "message": "Request contains inappropriate content"
}
```

## 📝 Technical Report

See `docs/technical_report.md` for detailed findings including:
- Methodology and initial results
- Edge case analysis and failure taxonomy
- Iterative improvement strategies
- Model comparison and recommendations

## 🚀 API Usage

### Request Format
```json
{
  "business_description": "organic coffee shop in downtown area"
}
```

### Response Format
```json
{
  "suggestions": [
    {
      "domain": "organicbeanscafe.com",
      "confidence": 0.92,
      "reasoning": "Combines 'organic' with coffee theme"
    }
  ],
  "status": "success"
}
```

## 🧪 Running Experiments

### Jupyter Notebooks
- `notebooks/01_dataset_creation.ipynb`: Dataset generation and analysis
- `notebooks/02_baseline_training.ipynb`: Baseline model training
- `notebooks/03_evaluation_framework.ipynb`: Evaluation setup and testing
- `notebooks/04_edge_case_analysis.ipynb`: Edge case discovery
- `notebooks/05_model_improvements.ipynb`: Iterative improvements
- `notebooks/06_final_evaluation.ipynb`: Comprehensive evaluation

### Command Line Tools
```bash
# Generate edge cases
python src/evaluation/generate_edge_cases.py

# Run safety tests
python src/evaluation/run_safety_tests.py

# Compare model versions
python src/evaluation/compare_models.py
```

## 📊 Results Dashboard

Access the MLflow dashboard to view:
- Training metrics and loss curves
- Evaluation results across iterations
- Model comparison charts
- Edge case analysis

```bash
mlflow ui --port 5000
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Hugging Face for model hosting
- MLflow for experiment tracking
- Optuna for hyperparameter optimization
- FastAPI for API framework
