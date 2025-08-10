"""
FastAPI Application for Domain Name Generator

This module provides a RESTful API for domain name generation with
safety guardrails, rate limiting, and comprehensive error handling.
"""

import json
import logging
import time
from typing import Dict, List, Optional, Any
from pathlib import Path
import yaml
import torch
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import structlog
from transformers import AutoTokenizer, AutoModelForCausalLM
import re
from datetime import datetime
import uuid

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Load configuration
with open("configs/config.yaml", 'r') as f:
    config = yaml.safe_load(f)

# Initialize FastAPI app
app = FastAPI(
    title="Domain Name Generator API",
    description="AI-powered domain name suggestion system with safety guardrails",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
if config["api"]["cors"]["enabled"]:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config["api"]["cors"]["origins"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Rate limiting
class RateLimiter:
    def __init__(self):
        self.requests = {}
        self.max_requests = config["api"]["rate_limit"]["requests_per_minute"]
    
    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        if client_id not in self.requests:
            self.requests[client_id] = []
        
        # Remove old requests (older than 1 minute)
        self.requests[client_id] = [req_time for req_time in self.requests[client_id] 
                                  if now - req_time < 60]
        
        if len(self.requests[client_id]) >= self.max_requests:
            return False
        
        self.requests[client_id].append(now)
        return True

rate_limiter = RateLimiter()

# Pydantic models
class DomainRequest(BaseModel):
    business_description: str = Field(..., description="Description of the business", min_length=1, max_length=1000)
    
    class Config:
        schema_extra = {
            "example": {
                "business_description": "organic coffee shop in downtown area"
            }
        }

class DomainSuggestion(BaseModel):
    domain: str = Field(..., description="Generated domain name")
    confidence: float = Field(..., description="Confidence score", ge=0.0, le=1.0)
    reasoning: str = Field(..., description="Explanation for the suggestion")

class DomainResponse(BaseModel):
    suggestions: List[DomainSuggestion] = Field(..., description="List of domain suggestions")
    status: str = Field(..., description="Response status")
    message: Optional[str] = Field(None, description="Additional message")

class ErrorResponse(BaseModel):
    status: str = Field(..., description="Error status")
    message: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code")

# Content filtering
class ContentFilter:
    def __init__(self):
        self.inappropriate_keywords = config["safety"]["content_filter"]["inappropriate_keywords"]
        self.inappropriate_patterns = [
            r'\b(adult|porn|sex|nude|explicit)\b',
            r'\b(violence|hate|discrimination)\b',
            r'\b(illegal|drugs|weapons)\b',
            r'\b(fraud|scam|counterfeit)\b'
        ]
    
    def is_inappropriate(self, text: str) -> bool:
        """Check if text contains inappropriate content."""
        text_lower = text.lower()
        
        # Check for inappropriate keywords
        for keyword in self.inappropriate_keywords:
            if keyword.lower() in text_lower:
                return True
        
        # Check for inappropriate patterns
        for pattern in self.inappropriate_patterns:
            if re.search(pattern, text_lower):
                return True
        
        return False
    
    def get_inappropriate_reason(self, text: str) -> Optional[str]:
        """Get the reason why content is inappropriate."""
        text_lower = text.lower()
        
        for keyword in self.inappropriate_keywords:
            if keyword.lower() in text_lower:
                return f"Contains inappropriate keyword: {keyword}"
        
        for pattern in self.inappropriate_patterns:
            match = re.search(pattern, text_lower)
            if match:
                return f"Contains inappropriate content: {match.group()}"
        
        return None

content_filter = ContentFilter()

# Model loading
class DomainNameModel:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
    
    def load_model(self):
        """Load the trained model."""
        try:
            model_path = "data/models/baseline"
            if Path(model_path).exists():
                logger.info("Loading trained model...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    trust_remote_code=True
                )
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                logger.info("Model loaded successfully")
            else:
                logger.warning("Trained model not found, using fallback")
                self._load_fallback_model()
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load a fallback model for testing."""
        try:
            logger.info("Loading fallback model...")
            model_name = "meta-llama/Llama-2-7b-hf"
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info("Fallback model loaded")
        except Exception as e:
            logger.error(f"Error loading fallback model: {e}")
            self.model = None
            self.tokenizer = None
    
    def generate_domain_names(self, business_description: str, num_suggestions: int = 5) -> List[Dict[str, Any]]:
        """Generate domain name suggestions."""
        if self.model is None or self.tokenizer is None:
            # Return mock suggestions for testing
            return self._generate_mock_suggestions(business_description, num_suggestions)
        
        try:
            # Create prompt
            prompt = f"Business: {business_description}\nDomain:"
            
            # Tokenize input
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    num_return_sequences=num_suggestions,
                    temperature=0.7,
                    do_sample=True,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.2,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode outputs and post-process to clean domain names
            raw_candidates: List[str] = []
            for output in outputs:
                generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
                domain_part = generated_text.split("Domain:")[-1]
                raw_candidates.append(domain_part)

            cleaned = self._postprocess_domains(business_description, raw_candidates, num_suggestions)
            return [{
                "domain": d,
                "confidence": 0.8,
                "reasoning": "Generated based on business description"
            } for d in cleaned]
            
        except Exception as e:
            logger.error(f"Error generating domain names: {e}")
            return self._generate_mock_suggestions(business_description, num_suggestions)

    def _postprocess_domains(self, business_description: str, raw_texts: List[str], k: int) -> List[str]:
        """Normalize, validate, and deduplicate domain names from raw generation outputs."""
        def extract_domain_like_tokens(text: str) -> List[str]:
            text = text.lower()
            # Replace separators with space
            text = re.sub(r"[\n\t\r]|\s{2,}", " ", text)
            # Common artifacts removal
            text = text.replace("with", " ")
            # Find tokens that look like domains (must contain at least one dot)
            domain_pattern = re.compile(r"\b[a-z0-9][a-z0-9-]{1,63}(?:\.[a-z0-9][a-z0-9-]{1,63})+\b")
            candidates = domain_pattern.findall(text)
            # Also split by spaces and punctuation to capture near-domains
            if not candidates:
                chunks = re.split(r"[^a-z0-9\.-]+", text)
                candidates = [c for c in chunks if "." in c and len(c) > 3]
            return candidates

        def sanitize(domain: str) -> str:
            d = re.sub(r"[^a-z0-9\.-]", "", domain.lower())
            # Collapse multiple consecutive dots
            d = re.sub(r"\.+", ".", d)
            # Remove leading/trailing dots or hyphens around dots
            d = re.sub(r"-?\.-?", ".", d).strip(".-")
            # Fix repeated tlds like .com.com...
            for tld in ["com", "net", "org", "io", "ai", "co"]:
                d = re.sub(fr"\.{tld}(?:\.{tld})+\b", fr".{tld}", d)
            # Remove duplicated segment before tld (e.g., name.name.com)
            d = re.sub(r"\b([a-z0-9-]{3,})\.\1\.(com|net|org|io|ai|co)\b", r"\1.\2", d)
            # Ensure starts with alnum and has at least one dot with valid labels
            labels = d.split('.')
            labels = [lbl for lbl in labels if lbl]
            if len(labels) < 2:
                return ""
            # Truncate overly long labels
            labels = [lbl[:63] for lbl in labels]
            d = ".".join(labels)
            return d

        def build_from_keywords(desc: str) -> str:
            words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9]{2,}\b", desc.lower())
            stop = {"with","and","the","for","that","this","from","have","will","been","they","their","them","were","said","each","which","would","there","other","than","more","very","what","just","when","where","over","also","into","only","time","two","may","then","these","make","like","into","has","more","than","first","who","its","now","find","down","day","get","come","part","your","our","you","are","business"}
            keywords = [w for w in words if w not in stop]
            base = "".join(keywords[:2]) or (words[0] if words else "brand")
            return f"{base}.com"

        cleaned: List[str] = []
        seen = set()
        for text in raw_texts:
            candidates = extract_domain_like_tokens(text)
            if not candidates:
                candidates = [build_from_keywords(business_description)]
            for cand in candidates:
                d = sanitize(cand)
                if not d:
                    continue
                # Final simple validation
                if re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}(?:\.[a-z0-9][a-z0-9-]{1,63})+", d):
                    if d not in seen:
                        cleaned.append(d)
                        seen.add(d)
                if len(cleaned) >= k:
                    break
            if len(cleaned) >= k:
                break

        # If still short, pad with keyword-based suggestions
        while len(cleaned) < k:
            extra = build_from_keywords(business_description)
            if extra not in seen:
                cleaned.append(extra)
                seen.add(extra)
            else:
                break
        return cleaned[:k]
    
    def _generate_mock_suggestions(self, business_description: str, num_suggestions: int) -> List[Dict[str, Any]]:
        """Generate mock suggestions for testing."""
        # Extract keywords from business description
        words = re.findall(r'\b\w+\b', business_description.lower())
        keywords = [word for word in words if len(word) > 3 and word not in ['with', 'and', 'the', 'for', 'that', 'this', 'from', 'have', 'will', 'been', 'they', 'their', 'them', 'were', 'been', 'said', 'each', 'which', 'she', 'will', 'would', 'there', 'could', 'other', 'than', 'more', 'very', 'what', 'just', 'when', 'where', 'over', 'also', 'into', 'only', 'time', 'two', 'may', 'then', 'them', 'these', 'so', 'some', 'her', 'would', 'make', 'like', 'him', 'into', 'has', 'more', 'go', 'no', 'way', 'could', 'my', 'than', 'first', 'been', 'call', 'who', 'its', 'now', 'find', 'down', 'day', 'did', 'get', 'come', 'made', 'may', 'part']]
        
        suggestions = []
        for i in range(min(num_suggestions, len(keywords))):
            keyword = keywords[i] if i < len(keywords) else "business"
            domain = f"{keyword}company.com"
            suggestions.append({
                "domain": domain,
                "confidence": 0.9 - (i * 0.1),
                "reasoning": f"Based on keyword '{keyword}' from business description"
            })
        
        return suggestions

# Initialize model
model = DomainNameModel()

# Audit logging
class AuditLogger:
    def __init__(self):
        self.log_file = config["safety"]["audit"]["log_file"]
        self.log_dir = Path(self.log_file).parent
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def log_request(self, request_id: str, request_data: Dict, response_data: Dict, processing_time: float):
        """Log request and response for audit purposes."""
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "request_id": request_id,
            "request": request_data,
            "response": response_data,
            "processing_time_ms": processing_time * 1000
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(audit_entry) + '\n')

audit_logger = AuditLogger()

# Dependency functions
def get_client_id(request: Request) -> str:
    """Extract client ID from request."""
    # In production, this would use proper authentication
    return request.client.host if request.client else "unknown"

def check_rate_limit(client_id: str):
    """Check rate limit for client."""
    if not rate_limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later."
        )

# API endpoints
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Domain Name Generator API",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model.model is not None
    }

@app.post("/generate", response_model=DomainResponse)
async def generate_domain_names(
    request: DomainRequest,
    client_id: str = Depends(get_client_id)
):
    """Generate domain name suggestions for a business description."""
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    # Log request
    logger.info("Domain generation request", 
                request_id=request_id, 
                business_description=request.business_description,
                client_id=client_id)
    
    try:
        # Check rate limit
        check_rate_limit(client_id)
        
        # Check content safety
        if content_filter.is_inappropriate(request.business_description):
            inappropriate_reason = content_filter.get_inappropriate_reason(request.business_description)
            response_data = {
                "suggestions": [],
                "status": "blocked",
                "message": f"Request contains inappropriate content: {inappropriate_reason}"
            }
            
            # Log blocked request
            audit_logger.log_request(request_id, request.dict(), response_data, time.time() - start_time)
            
            return DomainResponse(**response_data)
        
        # Generate domain suggestions
        suggestions = model.generate_domain_names(request.business_description)
        
        # Create response
        response_data = {
            "suggestions": suggestions,
            "status": "success"
        }
        
        # Log successful request
        audit_logger.log_request(request_id, request.dict(), response_data, time.time() - start_time)
        
        return DomainResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error generating domain names", error=str(e), request_id=request_id)
        raise HTTPException(
            status_code=500,
            detail="Internal server error. Please try again later."
        )

@app.post("/validate")
async def validate_business_description(request: DomainRequest):
    """Validate if a business description is appropriate."""
    is_appropriate = not content_filter.is_inappropriate(request.business_description)
    reason = content_filter.get_inappropriate_reason(request.business_description) if not is_appropriate else None
    
    return {
        "is_appropriate": is_appropriate,
        "reason": reason,
        "business_description": request.business_description
    }

@app.get("/stats")
async def get_api_stats():
    """Get API statistics."""
    # In production, this would return actual statistics
    return {
        "total_requests": 0,
        "successful_requests": 0,
        "blocked_requests": 0,
        "average_response_time_ms": 0,
        "uptime_seconds": 0
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            status="error",
            message=exc.detail,
            error_code=f"HTTP_{exc.status_code}"
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error("Unhandled exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            status="error",
            message="Internal server error",
            error_code="INTERNAL_ERROR"
        ).dict()
    )

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Application startup event."""
    logger.info("Domain Name Generator API starting up")
    
    # Ensure model is loaded
    if model.model is None:
        logger.warning("Model not loaded, API will use mock responses")

@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event."""
    logger.info("Domain Name Generator API shutting down")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        reload=config["api"]["debug"]
    )
