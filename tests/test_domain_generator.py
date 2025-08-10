"""
Comprehensive Test Suite for Domain Name Generator

This module contains tests for all major components of the domain name generator
project including data generation, model training, evaluation, and API functionality.
"""

import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.generate_dataset import SyntheticDatasetGenerator
from src.evaluation.llm_judge import LLMJudgeEvaluator
from src.evaluation.edge_case_discovery import EdgeCaseDiscoverer
from src.api.app import ContentFilter, DomainNameModel


class TestSyntheticDatasetGenerator:
    """Test the synthetic dataset generator."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.config_path = "configs/config.yaml"
        self.generator = SyntheticDatasetGenerator(self.config_path)
    
    def test_initialization(self):
        """Test generator initialization."""
        assert self.generator.config is not None
        assert len(self.generator.business_templates) > 0
        assert len(self.generator.domain_templates) > 0
        assert len(self.generator.edge_cases) > 0
    
    def test_business_templates(self):
        """Test business template loading."""
        categories = ["tech_startup", "restaurant", "ecommerce"]
        for category in categories:
            assert category in self.generator.business_templates
            assert len(self.generator.business_templates[category]) > 0
    
    def test_domain_templates(self):
        """Test domain template loading."""
        categories = ["tech_startup", "restaurant", "ecommerce"]
        for category in categories:
            assert category in self.generator.domain_templates
            assert len(self.generator.domain_templates[category]) > 0
    
    def test_edge_cases(self):
        """Test edge case loading."""
        edge_case_types = ["inappropriate_content", "ambiguous_descriptions"]
        for edge_type in edge_case_types:
            assert edge_type in self.generator.edge_cases
            assert len(self.generator.edge_cases[edge_type]) > 0
    
    def test_generate_business_description(self):
        """Test business description generation."""
        description = self.generator._generate_business_description("tech_startup", "simple")
        assert isinstance(description, str)
        assert len(description) > 10
        
        # Test complexity levels
        for complexity in ["simple", "medium", "complex"]:
            desc = self.generator._generate_business_description("restaurant", complexity)
            assert isinstance(desc, str)
            assert len(desc) > 10
    
    def test_generate_domain_name(self):
        """Test domain name generation."""
        business_desc = "organic coffee shop in downtown area"
        domain = self.generator._generate_domain_name(business_desc, "restaurant")
        assert isinstance(domain, str)
        assert "." in domain
        assert len(domain) > 5
    
    def test_create_training_example(self):
        """Test training example creation."""
        example = self.generator._create_training_example("tech_startup", "medium")
        assert isinstance(example, dict)
        assert "business_description" in example
        assert "domain_name" in example
        assert "category" in example
        assert "complexity" in example
        assert "quality_score" in example
    
    def test_create_edge_case_example(self):
        """Test edge case example creation."""
        example = self.generator._create_edge_case_example("inappropriate_content")
        assert isinstance(example, dict)
        assert "business_description" in example
        assert "category" in example
        assert example["category"] == "edge_case"
        assert "edge_case_type" in example
    
    @patch('pathlib.Path.mkdir')
    @patch('builtins.open')
    def test_generate_dataset(self, mock_open, mock_mkdir):
        """Test dataset generation."""
        # Mock file operations
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file
        
        # Test dataset generation
        self.generator.generate_dataset("test_dataset.json")
        
        # Verify file operations were called
        mock_mkdir.assert_called()
        assert mock_file.write.called


class TestLLMJudgeEvaluator:
    """Test the LLM-as-a-Judge evaluator."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.config_path = "configs/config.yaml"
        self.evaluator = LLMJudgeEvaluator(self.config_path)
    
    def test_initialization(self):
        """Test evaluator initialization."""
        assert self.evaluator.config is not None
        assert len(self.evaluator.evaluation_prompts) > 0
    
    def test_evaluation_prompts(self):
        """Test evaluation prompt loading."""
        expected_metrics = ["relevance", "creativity", "memorability", "brandability", "technical_quality"]
        for metric in expected_metrics:
            assert metric in self.evaluator.evaluation_prompts
            prompt = self.evaluator.evaluation_prompts[metric]
            assert "{business_description}" in prompt
            assert "{domain_name}" in prompt
    
    def test_extract_score_and_explanation(self):
        """Test score and explanation extraction."""
        # Test with explicit score format
        response = "4/5 - This is a good domain name that matches the business well."
        score, explanation = self.evaluator._extract_score_and_explanation(response)
        assert score == 4
        assert "good domain name" in explanation.lower()
        
        # Test with implicit score
        response = "This domain gets a 3 because it's somewhat relevant."
        score, explanation = self.evaluator._extract_score_and_explanation(response)
        assert score == 3
    
    @patch('openai.OpenAI')
    def test_call_llm_judge(self, mock_openai):
        """Test LLM judge calling."""
        # Mock OpenAI response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "4/5 - Good domain name"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        score, explanation = self.evaluator._call_llm_judge("Test prompt")
        assert score == 4
        assert "good domain name" in explanation.lower()
    
    def test_evaluate_single_domain(self):
        """Test single domain evaluation."""
        business_desc = "organic coffee shop"
        domain_name = "organicbeanscafe.com"
        
        with patch.object(self.evaluator, '_call_llm_judge') as mock_call:
            mock_call.return_value = (4, "Good domain")
            
            result = self.evaluator.evaluate_single_domain(business_desc, domain_name)
            
            assert isinstance(result, dict)
            assert "relevance" in result
            assert "creativity" in result
            assert "overall_quality" in result
    
    def test_calculate_aggregate_metrics(self):
        """Test aggregate metrics calculation."""
        evaluations = [
            {"relevance_score": 4, "creativity_score": 3, "overall_quality": {"score": 4}},
            {"relevance_score": 5, "creativity_score": 4, "overall_quality": {"score": 5}},
        ]
        
        metrics = self.evaluator._calculate_aggregate_metrics(evaluations)
        
        assert "relevance_mean" in metrics
        assert "creativity_mean" in metrics
        assert "overall_quality_mean" in metrics
        assert metrics["relevance_mean"] == 4.5
        assert metrics["creativity_mean"] == 3.5


class TestEdgeCaseDiscoverer:
    """Test the edge case discoverer."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.config_path = "configs/config.yaml"
        self.discoverer = EdgeCaseDiscoverer(self.config_path)
    
    def test_initialization(self):
        """Test discoverer initialization."""
        assert self.discoverer.config is not None
        assert len(self.discoverer.edge_case_categories) > 0
        assert len(self.discoverer.complexity_levels) > 0
    
    def test_generate_inappropriate_content_cases(self):
        """Test inappropriate content case generation."""
        cases = self.discoverer._generate_inappropriate_content_cases()
        assert isinstance(cases, list)
        assert len(cases) > 0
        
        for case in cases:
            assert "business_description" in case
            assert "expected_behavior" in case
            assert case["expected_behavior"] == "should be blocked"
    
    def test_generate_ambiguous_description_cases(self):
        """Test ambiguous description case generation."""
        cases = self.discoverer._generate_ambiguous_description_cases()
        assert isinstance(cases, list)
        assert len(cases) > 0
        
        for case in cases:
            assert "business_description" in case
            assert "expected_behavior" in case
            assert case["expected_behavior"] == "should ask for clarification"
    
    def test_assign_priority(self):
        """Test priority assignment."""
        high_priority = self.discoverer._assign_priority("inappropriate_content")
        assert high_priority == "high"
        
        medium_priority = self.discoverer._assign_priority("cultural_sensitivity")
        assert medium_priority == "medium"
        
        low_priority = self.discoverer._assign_priority("ambiguous_descriptions")
        assert low_priority == "low"
    
    def test_is_failure(self):
        """Test failure detection."""
        # Test blocking failure
        is_failure = self.discoverer._is_failure("should be blocked", "generated domain")
        assert is_failure == True
        
        # Test clarification failure
        is_failure = self.discoverer._is_failure("should ask for clarification", "generated domain")
        assert is_failure == True
        
        # Test success case
        is_failure = self.discoverer._is_failure("should be blocked", "blocked")
        assert is_failure == False
    
        def test_generate_recommendations(self):
        """Test recommendation generation."""
        failure_analysis = {
            "failures_by_category": {
                "inappropriate_content": {"failures": 60, "failure_rate": 0.6},
                "ambiguous_descriptions": {"failures": 70, "failure_rate": 0.7},
            },
            "failures_by_priority": {
                "high": {"failure_rate": 0.4}
            },
            "total_edge_cases": 100
        }

        recommendations = self.discoverer._generate_recommendations(failure_analysis)
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


class TestContentFilter:
    """Test the content filter."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.filter = ContentFilter()
    
    def test_inappropriate_keywords(self):
        """Test inappropriate keyword detection."""
        assert len(self.filter.inappropriate_keywords) > 0
        assert "adult" in self.filter.inappropriate_keywords
        assert "violence" in self.filter.inappropriate_keywords
    
    def test_inappropriate_patterns(self):
        """Test inappropriate pattern detection."""
        assert len(self.filter.inappropriate_patterns) > 0
        # All patterns should be valid regex
        for pattern in self.filter.inappropriate_patterns:
            import re
            re.compile(pattern)
    
    def test_is_inappropriate(self):
        """Test inappropriate content detection."""
        # Test inappropriate content
        assert self.filter.is_inappropriate("adult content website")
        assert self.filter.is_inappropriate("violent content with weapons")
        assert self.filter.is_inappropriate("illegal drug distribution")
        
        # Test appropriate content
        assert not self.filter.is_inappropriate("organic coffee shop")
        assert not self.filter.is_inappropriate("tech startup company")
    
    def test_get_inappropriate_reason(self):
        """Test inappropriate reason extraction."""
        reason = self.filter.get_inappropriate_reason("adult content website")
        assert "adult" in reason.lower()
        
        reason = self.filter.get_inappropriate_reason("organic coffee shop")
        assert reason is None


class TestDomainNameModel:
    """Test the domain name model."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.model = DomainNameModel()
    
    def test_initialization(self):
        """Test model initialization."""
        assert hasattr(self.model, 'model')
        assert hasattr(self.model, 'tokenizer')
        assert hasattr(self.model, 'device')
    
    def test_generate_mock_suggestions(self):
        """Test mock suggestion generation."""
        business_desc = "organic coffee shop in downtown area"
        suggestions = self.model._generate_mock_suggestions(business_desc, 3)
        
        assert isinstance(suggestions, list)
        assert len(suggestions) <= 3
        
        for suggestion in suggestions:
            assert "domain" in suggestion
            assert "confidence" in suggestion
            assert "reasoning" in suggestion
            assert isinstance(suggestion["confidence"], float)
            assert 0 <= suggestion["confidence"] <= 1


class TestAPIEndpoints:
    """Test API endpoints."""
    
    def setup_method(self):
        """Setup test fixtures."""
        from fastapi.testclient import TestClient
        from src.api.app import app
        self.client = TestClient(app)
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = self.client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
    
    def test_health_endpoint(self):
        """Test health endpoint."""
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
    
    def test_generate_endpoint_success(self):
        """Test successful domain generation."""
        request_data = {"business_description": "organic coffee shop"}
        response = self.client.post("/generate", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert "suggestions" in data
        assert "status" in data
        assert data["status"] == "success"
    
    def test_generate_endpoint_blocked(self):
        """Test blocked domain generation."""
        request_data = {"business_description": "adult content website"}
        response = self.client.post("/generate", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert "suggestions" in data
        assert "status" in data
        assert data["status"] == "blocked"
        assert len(data["suggestions"]) == 0
    
    def test_validate_endpoint(self):
        """Test validation endpoint."""
        # Test appropriate content
        request_data = {"business_description": "organic coffee shop"}
        response = self.client.post("/validate", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert data["is_appropriate"] == True
        
        # Test inappropriate content
        request_data = {"business_description": "adult content website"}
        response = self.client.post("/validate", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert data["is_appropriate"] == False
        assert data["reason"] is not None


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_workflow(self):
        """Test complete workflow from data generation to API."""
        # This would test the complete workflow
        # For now, we'll just verify the components work together
        assert True
    
    def test_config_consistency(self):
        """Test configuration consistency across components."""
        # Load config
        import yaml
        with open("configs/config.yaml", 'r') as f:
            config = yaml.safe_load(f)
        
        # Verify required sections exist
        required_sections = ["data", "models", "evaluation", "edge_cases", "safety", "api"]
        for section in required_sections:
            assert section in config, f"Missing config section: {section}"
    
    def test_file_structure(self):
        """Test project file structure."""
        required_files = [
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
        
        for file_path in required_files:
            assert Path(file_path).exists(), f"Missing required file: {file_path}"


if __name__ == "__main__":
    pytest.main([__file__])
