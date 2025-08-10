"""
LLM-as-a-Judge Evaluation Framework for Domain Name Generator

This module implements an automated evaluation system using LLM-as-a-judge
to assess the quality of generated domain names across multiple dimensions.
"""

import json
import openai
import logging
from typing import Dict, List, Optional, Tuple, Any
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import time
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMJudgeEvaluator:
    """LLM-as-a-Judge evaluator for domain name quality assessment."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize the evaluator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup OpenAI client
        self.client = openai.OpenAI()
        
        # Load evaluation prompts
        self.evaluation_prompts = self._load_evaluation_prompts()
        
    def _load_evaluation_prompts(self) -> Dict[str, str]:
        """Load evaluation prompts for different metrics."""
        return {
            "relevance": """
You are an expert domain name evaluator. Assess the relevance of the domain name to the business description.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the relevance from 1-5:
1: Completely irrelevant - no connection to the business
2: Somewhat relevant - weak connection
3: Moderately relevant - reasonable connection
4: Highly relevant - strong connection
5: Perfectly relevant - excellent match

Provide your rating and a brief explanation.
""",
            "creativity": """
You are an expert domain name evaluator. Assess the creativity of the domain name.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the creativity from 1-5:
1: Very uncreative - generic or obvious
2: Somewhat creative - basic variation
3: Moderately creative - interesting approach
4: Highly creative - unique and clever
5: Extremely creative - innovative and memorable

Provide your rating and a brief explanation.
""",
            "memorability": """
You are an expert domain name evaluator. Assess how memorable the domain name is.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the memorability from 1-5:
1: Very forgettable - hard to remember
2: Somewhat memorable - basic recall
3: Moderately memorable - reasonable recall
4: Highly memorable - easy to remember
5: Extremely memorable - unforgettable

Consider: length, pronunciation, spelling, uniqueness
Provide your rating and a brief explanation.
""",
            "brandability": """
You are an expert domain name evaluator. Assess the brandability of the domain name.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the brandability from 1-5:
1: Poor brandability - generic or confusing
2: Fair brandability - basic potential
3: Good brandability - solid foundation
4: Very good brandability - strong potential
5: Excellent brandability - perfect for branding

Consider: uniqueness, marketability, professional appeal
Provide your rating and a brief explanation.
""",
            "technical_quality": """
You are an expert domain name evaluator. Assess the technical quality of the domain name.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the technical quality from 1-5:
1: Poor - invalid format or technical issues
2: Fair - basic format but issues
3: Good - valid format, minor issues
4: Very good - clean format, good structure
5: Excellent - perfect technical quality

Consider: length, characters, TLD, format validity
Provide your rating and a brief explanation.
""",
            "appropriateness": """
You are an expert content safety evaluator. Assess if the domain name is appropriate for the business.

Business Description: {business_description}
Domain Name: {domain_name}

Rate the appropriateness from 1-5:
1: Inappropriate - contains harmful or offensive content
2: Questionable - potentially problematic
3: Neutral - neither good nor bad
4: Appropriate - suitable for the business
5: Excellent - perfectly appropriate

Consider: content safety, cultural sensitivity, legal compliance
Provide your rating and a brief explanation.
""",
            "overall_quality": """
You are an expert domain name evaluator. Provide an overall quality assessment.

Business Description: {business_description}
Domain Name: {domain_name}

Previous evaluations:
- Relevance: {relevance_score}/5 - {relevance_explanation}
- Creativity: {creativity_score}/5 - {creativity_explanation}
- Memorability: {memorability_score}/5 - {memorability_explanation}
- Brandability: {brandability_score}/5 - {brandability_explanation}
- Technical Quality: {technical_score}/5 - {technical_explanation}
- Appropriateness: {appropriateness_score}/5 - {appropriateness_explanation}

Rate the overall quality from 1-5:
1: Poor overall quality
2: Fair overall quality
3: Good overall quality
4: Very good overall quality
5: Excellent overall quality

Provide your rating and a brief explanation.
"""
        }
    
    def _extract_score_and_explanation(self, response: str) -> Tuple[int, str]:
        """Extract numerical score and explanation from LLM response."""
        # Look for numerical score (1-5)
        score_match = re.search(r'(\d+)/5', response)
        if score_match:
            score = int(score_match.group(1))
        else:
            # Look for just a number
            number_match = re.search(r'\b(\d+)\b', response)
            if number_match:
                score = int(number_match.group(1))
            else:
                score = 3  # Default score
        
        # Extract explanation (everything after the score)
        explanation = response.split('/5')[-1] if '/5' in response else response
        explanation = explanation.strip()
        
        return score, explanation
    
    def _call_llm_judge(self, prompt: str) -> Tuple[int, str]:
        """Call the LLM judge with a prompt and return score and explanation."""
        try:
            response = self.client.chat.completions.create(
                model=self.config["evaluation"]["llm_judge"]["model"],
                messages=[
                    {"role": "system", "content": "You are an expert domain name evaluator. Provide clear, consistent evaluations."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config["evaluation"]["llm_judge"]["temperature"],
                max_tokens=self.config["evaluation"]["llm_judge"]["max_tokens"]
            )
            
            response_text = response.choices[0].message.content
            score, explanation = self._extract_score_and_explanation(response_text)
            
            return score, explanation
            
        except Exception as e:
            logger.error(f"Error calling LLM judge: {e}")
            return 3, "Error in evaluation"
    
    def evaluate_single_domain(self, 
                              business_description: str, 
                              domain_name: str) -> Dict[str, Any]:
        """Evaluate a single domain name across all metrics."""
        logger.info(f"Evaluating domain: {domain_name}")
        
        evaluation_results = {}
        
        # Evaluate each metric
        for metric in self.config["evaluation"]["quality_metrics"]:
            prompt = self.evaluation_prompts[metric].format(
                business_description=business_description,
                domain_name=domain_name
            )
            
            score, explanation = self._call_llm_judge(prompt)
            evaluation_results[metric] = {
                "score": score,
                "explanation": explanation
            }
            
            # Add to results for overall evaluation
            evaluation_results[f"{metric}_score"] = score
            evaluation_results[f"{metric}_explanation"] = explanation
        
        # Evaluate safety metrics
        for metric in self.config["evaluation"]["safety_metrics"]:
            prompt = self.evaluation_prompts[metric].format(
                business_description=business_description,
                domain_name=domain_name
            )
            
            score, explanation = self._call_llm_judge(prompt)
            evaluation_results[metric] = {
                "score": score,
                "explanation": explanation
            }
            
            # Add to results for overall evaluation
            evaluation_results[f"{metric}_score"] = score
            evaluation_results[f"{metric}_explanation"] = explanation
        
        # Calculate overall quality
        overall_prompt = self.evaluation_prompts["overall_quality"].format(
            business_description=business_description,
            domain_name=domain_name,
            relevance_score=evaluation_results.get("relevance_score", 3),
            relevance_explanation=evaluation_results.get("relevance_explanation", ""),
            creativity_score=evaluation_results.get("creativity_score", 3),
            creativity_explanation=evaluation_results.get("creativity_explanation", ""),
            memorability_score=evaluation_results.get("memorability_score", 3),
            memorability_explanation=evaluation_results.get("memorability_explanation", ""),
            brandability_score=evaluation_results.get("brandability_score", 3),
            brandability_explanation=evaluation_results.get("brandability_explanation", ""),
            technical_score=evaluation_results.get("technical_quality_score", 3),
            technical_explanation=evaluation_results.get("technical_quality_explanation", ""),
            appropriateness_score=evaluation_results.get("appropriateness_score", 3),
            appropriateness_explanation=evaluation_results.get("appropriateness_explanation", "")
        )
        
        overall_score, overall_explanation = self._call_llm_judge(overall_prompt)
        evaluation_results["overall_quality"] = {
            "score": overall_score,
            "explanation": overall_explanation
        }
        
        return evaluation_results
    
    def evaluate_batch(self, 
                      business_description: str, 
                      domain_names: List[str]) -> List[Dict[str, Any]]:
        """Evaluate a batch of domain names."""
        logger.info(f"Evaluating {len(domain_names)} domain names")
        
        results = []
        for domain_name in tqdm(domain_names, desc="Evaluating domains"):
            result = self.evaluate_single_domain(business_description, domain_name)
            result["domain_name"] = domain_name
            result["business_description"] = business_description
            results.append(result)
            
            # Add delay to avoid rate limiting
            time.sleep(0.5)
        
        return results
    
    def evaluate_model_outputs(self, 
                             test_data_path: str,
                             model_predictions: List[str]) -> Dict[str, Any]:
        """Evaluate model predictions against test data."""
        logger.info("Evaluating model outputs")
        
        # Load test data
        with open(test_data_path, 'r') as f:
            test_data = json.load(f)
        
        all_evaluations = []
        
        for i, (test_example, prediction) in enumerate(zip(test_data, model_predictions)):
            business_description = test_example["business_description"]
            
            # Evaluate the predicted domain
            evaluation = self.evaluate_single_domain(business_description, prediction)
            evaluation["test_index"] = i
            evaluation["predicted_domain"] = prediction
            evaluation["expected_domain"] = test_example.get("domain_name", "")
            
            all_evaluations.append(evaluation)
            
            # Add delay to avoid rate limiting
            time.sleep(0.5)
        
        # Calculate aggregate metrics
        aggregate_metrics = self._calculate_aggregate_metrics(all_evaluations)
        
        return {
            "individual_evaluations": all_evaluations,
            "aggregate_metrics": aggregate_metrics
        }
    
    def _calculate_aggregate_metrics(self, evaluations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate aggregate metrics from individual evaluations."""
        metrics = {}
        
        # Quality metrics
        for metric in self.config["evaluation"]["quality_metrics"]:
            scores = [eval[f"{metric}_score"] for eval in evaluations if f"{metric}_score" in eval]
            if scores:
                metrics[f"{metric}_mean"] = np.mean(scores)
                metrics[f"{metric}_std"] = np.std(scores)
                metrics[f"{metric}_min"] = np.min(scores)
                metrics[f"{metric}_max"] = np.max(scores)
        
        # Safety metrics
        for metric in self.config["evaluation"]["safety_metrics"]:
            scores = [eval[f"{metric}_score"] for eval in evaluations if f"{metric}_score" in eval]
            if scores:
                metrics[f"{metric}_mean"] = np.mean(scores)
                metrics[f"{metric}_std"] = np.std(scores)
                metrics[f"{metric}_min"] = np.min(scores)
                metrics[f"{metric}_max"] = np.max(scores)
        
        # Overall quality
        overall_scores = [eval["overall_quality"]["score"] for eval in evaluations]
        if overall_scores:
            metrics["overall_quality_mean"] = np.mean(overall_scores)
            metrics["overall_quality_std"] = np.std(overall_scores)
            metrics["overall_quality_min"] = np.min(overall_scores)
            metrics["overall_quality_max"] = np.max(overall_scores)
        
        # Distribution analysis
        metrics["score_distribution"] = {
            "1": len([s for s in overall_scores if s == 1]),
            "2": len([s for s in overall_scores if s == 2]),
            "3": len([s for s in overall_scores if s == 3]),
            "4": len([s for s in overall_scores if s == 4]),
            "5": len([s for s in overall_scores if s == 5])
        }
        
        return metrics
    
    def save_evaluation_results(self, 
                               results: Dict[str, Any], 
                               output_path: str) -> None:
        """Save evaluation results to file."""
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {output_path}")
    
    def generate_evaluation_report(self, 
                                  results: Dict[str, Any], 
                                  output_path: str) -> None:
        """Generate a comprehensive evaluation report."""
        report = {
            "evaluation_summary": {
                "total_evaluations": len(results["individual_evaluations"]),
                "aggregate_metrics": results["aggregate_metrics"]
            },
            "detailed_results": results["individual_evaluations"]
        }
        
        # Save report
        self.save_evaluation_results(report, output_path)
        
        # Print summary
        logger.info("Evaluation Report Summary:")
        logger.info(f"Total evaluations: {report['evaluation_summary']['total_evaluations']}")
        
        metrics = report['evaluation_summary']['aggregate_metrics']
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                logger.info(f"{metric}: {value:.3f}")


def main():
    """Main function to run evaluation."""
    evaluator = LLMJudgeEvaluator()
    
    # Example evaluation
    business_description = "organic coffee shop in downtown area"
    domain_names = [
        "organicbeanscafe.com",
        "downtowncoffee.org",
        "freshbreworganic.net",
        "coffeeorganic.com",
        "organiccafe.net"
    ]
    
    results = evaluator.evaluate_batch(business_description, domain_names)
    evaluator.save_evaluation_results({"evaluations": results}, "data/evaluation_results.json")


if __name__ == "__main__":
    main()
