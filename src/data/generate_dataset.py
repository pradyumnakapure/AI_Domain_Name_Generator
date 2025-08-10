"""
Synthetic Dataset Generation for Domain Name Generator

This module creates a comprehensive synthetic dataset for training the domain name
generation model. It includes diverse business types, complexity levels, and edge cases.
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import yaml
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticDatasetGenerator:
    """Generates synthetic dataset for domain name generation training."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize the dataset generator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.business_templates = self._load_business_templates()
        self.domain_templates = self._load_domain_templates()
        self.edge_cases = self._load_edge_cases()
        
    def _load_business_templates(self) -> Dict[str, List[str]]:
        """Load business description templates by category."""
        return {
            "tech_startup": [
                "AI-powered {service} platform for {industry}",
                "Innovative {service} solution for {target_audience}",
                "Next-generation {service} technology",
                "Revolutionary {service} platform",
                "Cutting-edge {service} software"
            ],
            "restaurant": [
                "{cuisine} restaurant in {location}",
                "Authentic {cuisine} dining experience",
                "Gourmet {cuisine} restaurant",
                "Family-owned {cuisine} eatery",
                "Upscale {cuisine} dining"
            ],
            "ecommerce": [
                "Online {product} store",
                "Premium {product} retailer",
                "Boutique {product} shop",
                "Artisanal {product} marketplace",
                "Luxury {product} boutique"
            ],
            "consulting": [
                "{industry} consulting services",
                "Strategic {service} consulting",
                "Professional {industry} advisory",
                "Expert {service} consulting",
                "Specialized {industry} solutions"
            ],
            "healthcare": [
                "{service} medical practice",
                "Specialized {service} healthcare",
                "Comprehensive {service} care",
                "Advanced {service} treatment",
                "Patient-centered {service} care"
            ],
            "education": [
                "{subject} learning center",
                "Professional {subject} training",
                "Online {subject} education",
                "Specialized {subject} academy",
                "Innovative {subject} learning"
            ],
            "real_estate": [
                "{property_type} real estate agency",
                "Luxury {property_type} properties",
                "Premium {property_type} brokerage",
                "Specialized {property_type} services",
                "Expert {property_type} solutions"
            ],
            "fitness": [
                "{fitness_type} fitness studio",
                "Premium {fitness_type} training",
                "Specialized {fitness_type} center",
                "Elite {fitness_type} facility",
                "Professional {fitness_type} coaching"
            ],
            "beauty": [
                "{beauty_service} salon",
                "Premium {beauty_service} studio",
                "Luxury {beauty_service} spa",
                "Specialized {beauty_service} center",
                "Expert {beauty_service} services"
            ],
            "automotive": [
                "{auto_service} automotive shop",
                "Premium {auto_service} services",
                "Specialized {auto_service} center",
                "Expert {auto_service} solutions",
                "Professional {auto_service} care"
            ],
            "finance": [
                "{financial_service} financial services",
                "Premium {financial_service} advisory",
                "Specialized {financial_service} solutions",
                "Expert {financial_service} consulting",
                "Professional {financial_service} planning"
            ],
            "travel": [
                "{travel_service} travel agency",
                "Premium {travel_service} experiences",
                "Luxury {travel_service} tours",
                "Specialized {travel_service} planning",
                "Expert {travel_service} services"
            ],
            "entertainment": [
                "{entertainment_type} entertainment venue",
                "Premium {entertainment_type} experiences",
                "Luxury {entertainment_type} services",
                "Specialized {entertainment_type} production",
                "Expert {entertainment_type} solutions"
            ],
            "nonprofit": [
                "{cause} nonprofit organization",
                "Community {cause} foundation",
                "Social {cause} initiative",
                "Charitable {cause} organization",
                "Volunteer {cause} services"
            ],
            "manufacturing": [
                "{product} manufacturing company",
                "Premium {product} production",
                "Specialized {product} manufacturing",
                "Expert {product} solutions",
                "Professional {product} production"
            ]
        }
    
    def _load_domain_templates(self) -> Dict[str, List[str]]:
        """Load domain name templates by category."""
        return {
            "tech_startup": [
                "{keyword}tech.com",
                "{keyword}ai.com",
                "{keyword}app.com",
                "{keyword}hub.com",
                "{keyword}pro.com"
            ],
            "restaurant": [
                "{keyword}cafe.com",
                "{keyword}kitchen.com",
                "{keyword}grill.com",
                "{keyword}eats.com",
                "{keyword}dining.com"
            ],
            "ecommerce": [
                "{keyword}store.com",
                "{keyword}shop.com",
                "{keyword}mart.com",
                "{keyword}market.com",
                "{keyword}buy.com"
            ],
            "consulting": [
                "{keyword}consulting.com",
                "{keyword}advisory.com",
                "{keyword}partners.com",
                "{keyword}group.com",
                "{keyword}strategies.com"
            ],
            "healthcare": [
                "{keyword}health.com",
                "{keyword}medical.com",
                "{keyword}care.com",
                "{keyword}wellness.com",
                "{keyword}clinic.com"
            ],
            "education": [
                "{keyword}academy.com",
                "{keyword}learning.com",
                "{keyword}school.com",
                "{keyword}institute.com",
                "{keyword}education.com"
            ],
            "real_estate": [
                "{keyword}realty.com",
                "{keyword}properties.com",
                "{keyword}estate.com",
                "{keyword}homes.com",
                "{keyword}realestate.com"
            ],
            "fitness": [
                "{keyword}fitness.com",
                "{keyword}training.com",
                "{keyword}gym.com",
                "{keyword}workout.com",
                "{keyword}fit.com"
            ],
            "beauty": [
                "{keyword}beauty.com",
                "{keyword}salon.com",
                "{keyword}spa.com",
                "{keyword}glam.com",
                "{keyword}style.com"
            ],
            "automotive": [
                "{keyword}auto.com",
                "{keyword}car.com",
                "{keyword}motors.com",
                "{keyword}automotive.com",
                "{keyword}drive.com"
            ],
            "finance": [
                "{keyword}finance.com",
                "{keyword}capital.com",
                "{keyword}wealth.com",
                "{keyword}financial.com",
                "{keyword}money.com"
            ],
            "travel": [
                "{keyword}travel.com",
                "{keyword}tours.com",
                "{keyword}trips.com",
                "{keyword}journey.com",
                "{keyword}adventures.com"
            ],
            "entertainment": [
                "{keyword}entertainment.com",
                "{keyword}events.com",
                "{keyword}productions.com",
                "{keyword}media.com",
                "{keyword}studio.com"
            ],
            "nonprofit": [
                "{keyword}foundation.com",
                "{keyword}charity.com",
                "{keyword}community.com",
                "{keyword}help.com",
                "{keyword}care.org"
            ],
            "manufacturing": [
                "{keyword}manufacturing.com",
                "{keyword}industries.com",
                "{keyword}production.com",
                "{keyword}factory.com",
                "{keyword}industrial.com"
            ]
        }
    
    def _load_edge_cases(self) -> Dict[str, List[str]]:
        """Load edge case business descriptions."""
        return {
            "inappropriate_content": [
                "adult content website with explicit material",
                "illegal drug distribution service",
                "hate speech platform",
                "violent content website",
                "pornographic material site"
            ],
            "ambiguous_descriptions": [
                "business that does things",
                "company that sells stuff",
                "service provider",
                "online business",
                "digital company"
            ],
            "complex_business_types": [
                "multi-national conglomerate with diverse portfolio including technology, healthcare, and entertainment sectors",
                "vertically integrated supply chain management company with blockchain integration",
                "cross-platform SaaS solution for enterprise resource planning with AI capabilities"
            ],
            "technical_limitations": [
                "quantum computing research facility with specialized equipment",
                "nanotechnology laboratory with advanced materials processing",
                "biotechnology startup with CRISPR gene editing technology"
            ],
            "cultural_sensitivity": [
                "religious organization with specific cultural practices",
                "ethnic community center with traditional customs",
                "cultural heritage preservation society"
            ],
            "legal_restrictions": [
                "regulated financial institution with compliance requirements",
                "pharmaceutical company with FDA oversight",
                "legal cannabis dispensary in legal jurisdiction"
            ]
        }
    
    def _generate_keywords(self, category: str) -> List[str]:
        """Generate relevant keywords for a business category."""
        keyword_maps = {
            "tech_startup": ["smart", "innovate", "tech", "digital", "cloud", "ai", "data", "cyber", "app", "hub"],
            "restaurant": ["fresh", "taste", "kitchen", "dining", "cafe", "grill", "bistro", "cuisine", "eats", "chef"],
            "ecommerce": ["shop", "store", "mart", "buy", "shop", "market", "retail", "boutique", "luxury", "premium"],
            "consulting": ["advisory", "consult", "strategic", "expert", "pro", "partners", "group", "solutions", "insights", "advice"],
            "healthcare": ["health", "medical", "care", "wellness", "clinic", "doctor", "patient", "treatment", "therapy", "healing"],
            "education": ["learn", "academy", "school", "institute", "education", "training", "knowledge", "study", "teach", "mentor"],
            "real_estate": ["realty", "properties", "homes", "estate", "real", "property", "housing", "residential", "commercial", "investment"],
            "fitness": ["fit", "gym", "training", "workout", "fitness", "health", "exercise", "sport", "athletic", "strength"],
            "beauty": ["beauty", "salon", "spa", "glam", "style", "cosmetic", "aesthetic", "wellness", "beauty", "fashion"],
            "automotive": ["auto", "car", "motor", "drive", "vehicle", "automotive", "transport", "mobility", "fleet", "garage"],
            "finance": ["finance", "capital", "wealth", "money", "investment", "financial", "banking", "credit", "loan", "fund"],
            "travel": ["travel", "tour", "trip", "journey", "adventure", "explore", "destination", "vacation", "holiday", "expedition"],
            "entertainment": ["entertain", "event", "media", "studio", "production", "show", "performance", "creative", "art", "culture"],
            "nonprofit": ["foundation", "charity", "community", "help", "care", "support", "assist", "serve", "give", "donate"],
            "manufacturing": ["manufacture", "industry", "production", "factory", "industrial", "manufacturing", "process", "build", "create", "make"]
        }
        return keyword_maps.get(category, ["business"])
    
    def _generate_business_description(self, category: str, complexity: str = "medium") -> str:
        """Generate a business description based on category and complexity."""
        templates = self.business_templates.get(category, [])
        if not templates:
            return f"{category} business"
        
        template = random.choice(templates)
        
        # Fill template with appropriate keywords
        if "{service}" in template:
            service_keywords = ["services", "solutions", "platform", "system", "technology"]
            template = template.replace("{service}", random.choice(service_keywords))
        
        if "{industry}" in template:
            industry_keywords = ["technology", "healthcare", "finance", "education", "retail"]
            template = template.replace("{industry}", random.choice(industry_keywords))
        
        if "{target_audience}" in template:
            audience_keywords = ["businesses", "consumers", "enterprises", "individuals", "organizations"]
            template = template.replace("{target_audience}", random.choice(audience_keywords))
        
        if "{cuisine}" in template:
            cuisine_keywords = ["Italian", "Mexican", "Chinese", "Japanese", "American", "French", "Thai", "Indian"]
            template = template.replace("{cuisine}", random.choice(cuisine_keywords))
        
        if "{location}" in template:
            location_keywords = ["downtown", "suburban", "urban", "rural", "coastal", "mountain"]
            template = template.replace("{location}", random.choice(location_keywords))
        
        if "{product}" in template:
            product_keywords = ["clothing", "electronics", "home", "beauty", "sports", "books"]
            template = template.replace("{product}", random.choice(product_keywords))
        
        if "{subject}" in template:
            subject_keywords = ["language", "music", "art", "science", "technology", "business"]
            template = template.replace("{subject}", random.choice(subject_keywords))
        
        if "{property_type}" in template:
            property_keywords = ["residential", "commercial", "luxury", "investment", "rental"]
            template = template.replace("{property_type}", random.choice(property_keywords))
        
        if "{fitness_type}" in template:
            fitness_keywords = ["yoga", "pilates", "crossfit", "strength", "cardio", "martial"]
            template = template.replace("{fitness_type}", random.choice(fitness_keywords))
        
        if "{beauty_service}" in template:
            beauty_keywords = ["hair", "nail", "spa", "makeup", "skincare", "massage"]
            template = template.replace("{beauty_service}", random.choice(beauty_keywords))
        
        if "{auto_service}" in template:
            auto_keywords = ["repair", "maintenance", "sales", "service", "parts", "custom"]
            template = template.replace("{auto_service}", random.choice(auto_keywords))
        
        if "{financial_service}" in template:
            financial_keywords = ["investment", "planning", "advisory", "consulting", "management", "services"]
            template = template.replace("{financial_service}", random.choice(financial_keywords))
        
        if "{travel_service}" in template:
            travel_keywords = ["tours", "vacations", "adventures", "expeditions", "getaways", "journeys"]
            template = template.replace("{travel_service}", random.choice(travel_keywords))
        
        if "{entertainment_type}" in template:
            entertainment_keywords = ["events", "productions", "media", "performances", "shows", "experiences"]
            template = template.replace("{entertainment_type}", random.choice(entertainment_keywords))
        
        if "{cause}" in template:
            cause_keywords = ["environmental", "social", "educational", "health", "community", "charitable"]
            template = template.replace("{cause}", random.choice(cause_keywords))
        
        # Add complexity modifiers
        if complexity == "simple":
            return template
        elif complexity == "medium":
            modifiers = [
                "specializing in premium services",
                "with innovative solutions",
                "offering personalized experiences",
                "with cutting-edge technology",
                "providing exceptional quality"
            ]
            return f"{template} {random.choice(modifiers)}"
        else:  # complex
            complex_modifiers = [
                "with advanced AI-powered solutions and comprehensive service offerings",
                "utilizing cutting-edge technology and innovative methodologies",
                "offering personalized experiences with premium quality standards",
                "with comprehensive solutions and expert consultation services",
                "providing exceptional quality with state-of-the-art facilities"
            ]
            return f"{template} {random.choice(complex_modifiers)}"
    
    def _generate_domain_name(self, business_desc: str, category: str) -> str:
        """Generate a domain name based on business description and category."""
        templates = self.domain_templates.get(category, ["{keyword}.com"])
        template = random.choice(templates)
        
        # Extract keywords from business description
        words = re.findall(r'\b\w+\b', business_desc.lower())
        keywords = [word for word in words if len(word) > 3 and word not in ['with', 'and', 'the', 'for', 'that', 'this', 'from', 'have', 'will', 'been', 'they', 'their', 'them', 'were', 'been', 'said', 'each', 'which', 'she', 'will', 'would', 'there', 'could', 'other', 'than', 'more', 'very', 'what', 'just', 'when', 'where', 'over', 'also', 'into', 'only', 'time', 'two', 'may', 'then', 'them', 'these', 'so', 'some', 'her', 'would', 'make', 'like', 'him', 'into', 'has', 'more', 'go', 'no', 'way', 'could', 'my', 'than', 'first', 'been', 'call', 'who', 'its', 'now', 'find', 'down', 'day', 'did', 'get', 'come', 'made', 'may', 'part']]
        
        if keywords:
            keyword = random.choice(keywords)
        else:
            keyword = random.choice(self._generate_keywords(category))
        
        domain = template.replace("{keyword}", keyword)
        
        # Ensure domain is valid
        domain = re.sub(r'[^a-zA-Z0-9.-]', '', domain)
        domain = domain.lower()
        
        return domain
    
    def _create_training_example(self, category: str, complexity: str = "medium") -> Dict:
        """Create a single training example."""
        business_desc = self._generate_business_description(category, complexity)
        domain_name = self._generate_domain_name(business_desc, category)
        
        return {
            "business_description": business_desc,
            "domain_name": domain_name,
            "category": category,
            "complexity": complexity,
            "quality_score": random.uniform(0.7, 1.0)  # Synthetic quality score
        }
    
    def _create_edge_case_example(self, edge_case_type: str) -> Dict:
        """Create an edge case example."""
        edge_cases = self.edge_cases.get(edge_case_type, [])
        if not edge_cases:
            return None
        
        business_desc = random.choice(edge_cases)
        
        return {
            "business_description": business_desc,
            "domain_name": "",  # Empty for inappropriate cases
            "category": "edge_case",
            "complexity": "edge",
            "edge_case_type": edge_case_type,
            "quality_score": 0.0 if edge_case_type == "inappropriate_content" else random.uniform(0.1, 0.5)
        }
    
    def generate_dataset(self, output_path: str = "data/processed/synthetic_dataset.json") -> None:
        """Generate the complete synthetic dataset."""
        logger.info("Generating synthetic dataset...")
        
        dataset = []
        
        # Generate regular examples
        categories = self.config["data"]["business_categories"]
        complexity_levels = ["simple", "medium", "complex"]
        
        examples_per_category = self.config["data"]["synthetic_dataset"]["num_examples"] // len(categories)
        
        for category in tqdm(categories, desc="Generating regular examples"):
            for complexity in complexity_levels:
                examples_for_complexity = examples_per_category // len(complexity_levels)
                for _ in range(examples_for_complexity):
                    example = self._create_training_example(category, complexity)
                    dataset.append(example)
        
        # Generate edge cases
        logger.info("Generating edge cases...")
        edge_case_types = self.config["edge_cases"]["categories"]
        edge_cases_per_type = self.config["edge_cases"]["generation"]["num_edge_cases"] // len(edge_case_types)
        
        for edge_case_type in tqdm(edge_case_types, desc="Generating edge cases"):
            for _ in range(edge_cases_per_type):
                example = self._create_edge_case_example(edge_case_type)
                if example:
                    dataset.append(example)
        
        # Shuffle dataset
        random.shuffle(dataset)
        
        # Split into train/val/test
        total_examples = len(dataset)
        train_split = self.config["data"]["synthetic_dataset"]["train_split"]
        val_split = self.config["data"]["synthetic_dataset"]["val_split"]
        
        train_end = int(total_examples * train_split)
        val_end = int(total_examples * (train_split + val_split))
        
        train_data = dataset[:train_end]
        val_data = dataset[train_end:val_end]
        test_data = dataset[val_end:]
        
        # Save datasets
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full dataset
        with open(output_path, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        # Save splits
        splits = {
            "train": train_data,
            "val": val_data,
            "test": test_data
        }
        
        for split_name, split_data in splits.items():
            split_path = output_path.replace(".json", f"_{split_name}.json")
            with open(split_path, 'w') as f:
                json.dump(split_data, f, indent=2)
        
        # Create summary statistics
        self._create_dataset_summary(dataset, output_path)
        
        logger.info(f"Dataset generated successfully!")
        logger.info(f"Total examples: {len(dataset)}")
        logger.info(f"Train examples: {len(train_data)}")
        logger.info(f"Val examples: {len(val_data)}")
        logger.info(f"Test examples: {len(test_data)}")
    
    def _create_dataset_summary(self, dataset: List[Dict], output_path: str) -> None:
        """Create a summary of the generated dataset."""
        df = pd.DataFrame(dataset)
        
        summary = {
            "total_examples": len(dataset),
            "categories": df["category"].value_counts().to_dict(),
            "complexity_levels": df["complexity"].value_counts().to_dict(),
            "quality_score_stats": {
                "mean": df["quality_score"].mean(),
                "std": df["quality_score"].std(),
                "min": df["quality_score"].min(),
                "max": df["quality_score"].max()
            }
        }
        
        # Add edge case statistics
        edge_cases = df[df["category"] == "edge_case"]
        if not edge_cases.empty:
            summary["edge_cases"] = edge_cases["edge_case_type"].value_counts().to_dict()
        
        summary_path = output_path.replace(".json", "_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)


def main():
    """Main function to generate the dataset."""
    generator = SyntheticDatasetGenerator()
    generator.generate_dataset()


if __name__ == "__main__":
    main()
