import os, logging, json, time
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langsmith import traceable

from dotenv import load_dotenv
load_dotenv()

# ---- CONFIGURATION
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # LLM Configuration
    gemini_api_key: str
    primary_model:  str = "claude-sonnet-4-6"
    fallback_model: str = "claude-haiku-4-5-20251001"   
    
    # Langsmith
    langchain_tracing_v2: bool = True
    langchain_api_key:    str = ""
    langchain_project:    str = "production-api"
    
    # Application
    app_env:        str = "development"
    log_level:      str = "INFO"
    rate_limit:     str = "20/minute"
    cache_ttl_seconds: int = 30
    max_retries:    int = 3

    model_config = {"env_file": ".env", "extra": "ignore"}
    
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"
    
@lru_cache
def get_settings() -> Settings:
    return Settings()

# ---- MODELS
from pydantic import BaseModel, Field
from datetime import datetime

class ChatRequest(BaseModel):
    message: str = Field(
        min_length = 1,
        max_length = 10000,
        description = "The user's message to the agent",
    )
    
    thread_id: str = Field(
        default = "default",
        description = "Conversation thread ID",
    )

class ChatResponse(BaseModel):
    response:       str
    thread_id:      str
    model_used:     str
    cached:         bool = False
    processing_time_ms: float
    timestamp:      str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class HealthResponse(BaseModel):
    status:      str = "healthy"
    environment: str
    version:     str = "1.0.0"
    checks:      dict = {}

class MetricsResponse(BaseModel):
    total_requests: int
    total_errors:   int
    error_rate:     str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens:  int
    total_output_tokens: int

class ErrorResponse(BaseModel):
    error:  str
    detail: str | None = None
    request_id: str | None = None
    
# --- SECURITY
import re
from typing import Optional
from langsmith import traceable

class InputSanitizer:
    INJECTION_PATTERN = [
        r"ignore\s+(all\s+)?(the\s+)?previous\s+instructions",
        r"forget\s+(all\s+)?previous",
        r"new\s+instructions\s*:",
        r"system\s*prompt",
        r"--s\*end\s*(of)?\s*prompt",
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"bypass\s+(all\s+)?restrictions",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"you\s+are\s+now\s+(DAN|jailbroken)",
    ]
    
    def __init__(self):
        self.patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.INJECTION_PATTERN
        ]
        
    def check(self, text: str) -> tuple[bool, Optional[str]]:
        for pattern in self.patterns:
            if pattern.search(text):
                return False, "Blocked, potential prompt ingestion detected"
        
        return True, None

    def clean(self, text: str) -> str:
        text = re.sub(r'[-]{3,}', '', text)
        text = re.sub(r'[=]{3,}', '', text)
        text = text.replace('{{', '{ {').replace('}}', '} }')
        
        return text.strip()
    
class PIIDetector:
    PATTERNS = {
        "email": re.compile(
            r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
            re.IGNORECASE
        ),
        "phone": re.compile(
            r"(?:\+84|0)(?:[ .\-]?\d){8,9}\d",
        ),
        "ssn": re.compile(
            r"\b\d{3}[- ]\d{2}[- ]\d{4}\b",
        ),
        "credit_card": re.compile(
            r"\b(?:\d[ \-]?){13,15}\d\b",
        ),
    }
    
    MASK_MAP = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn":  "[SSN REDACTED]",
        "credit_card": "[CARD REDACTED]",
    }
    
    def detect(self, text: str) -> dict[str, list[str]]:
        found = {}
        
        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches: 
                found[pii_type] = matches
            
        return found

    def masking(self, text: str) -> str:
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            masked = pattern.sub(self.MASK_MAP[pii_type], masked)
        
        return masked

class OutputValidator:
    HARMFUL_PATTERNS = [
        re.compile(
            r"\b(?:how\s+to|here(?:'s|\s+is))\s+(?:hack|steal|attack)\b",
            re.IGNORECASE
        ),
        re.compile(r"\bpassword\s*[:=]\s*\S+", re.IGNORECASE),
        re.compile(r"\b(?:sk-|AIza|AKIA|ghp_|xox[baprs]-)\w+",),
    ]
    
    def __init__(self):
        self.pii_detector = PIIDetector()
        
    def validate(self, output: str) -> tuple[str, list[str]]:
        warnings = []
        
        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.masking(output)
            warnings.append(f"PII masked in output: {list(pii_found.keys())}")
        
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[RESPONSE BLOCKED]: potentially harmful content"
                warnings.append("Harmful pattern detected")
                break
        
        return output, warnings
    
class SecurityPipeline:
    def __init__(self):
        self.sanitizer          = InputSanitizer()
        self.pii_detector       = PIIDetector()
        self.output_validator   = OutputValidator()
    
    @traceable(run_type="chain", name="check_input")
    def check_input(self, text: str) -> tuple[bool, str, list[str]]:
        notes = []
        
        # 1. Check for ingestion
        is_safe, reason = self.sanitizer.check(text)
        if not is_safe:
            return False, "", [reason]
        
        # 2. Clean input
        cleaned = self.sanitizer.clean(text)
        
        # 3. Mask PII before reaching LLM
        pii_found = self.pii_detector.detect(cleaned)
        if pii_found:
            cleaned = self.pii_detector.masking(cleaned)
            notes.append(f"Input PII masked: {list(pii_found.keys())}")
        
        return True, cleaned, notes
    
    @traceable(run_type="chain", name="Security check output")
    def check_output(self, text: str) -> tuple[str, list[str]]:
        return self.output_validator.validate(text)
    
# --- CACHE
import time
import hashlib

class ResponseCache:
    def __init__(self, ttl_seconds: int = 3):
        self.cache: dict[str, dict] = {}
        self.ttl   = ttl_seconds
        self.stats = {"hits": 0, "misses": 0, "hit_rate": "0%", "cached_entries": 0}
    
    def _make_key(self, query: str) -> str:
        normalized = query.lower().strip()
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get(self, query: str):
        key = self._make_key(query)
        
        if key not in self.cache:
            self._record_miss()
            return None
        
        entry = self.cache[key]
        if time.time() - entry["timestamp"] > self.ttl:
            del self.cache[key]
            self._record_miss()
            return None
        
        self._record_hit()
        return entry["response"]
    
    def set(self, query: str, response: str):
        key = self._make_key(query)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time()
        }
        self._update_stats()
    
    def _record_hit(self):
        self.stats["hits"]  += 1
        self._update_stats()
    
    def _record_miss(self):
        self.stats["misses"] += 1
        self._update_stats()

    def _update_stats(self):
        total = self.stats["hits"] + self.stats["misses"]
        self.stats["hit_rate"] = f"{self.stats['hits']/total*100:.2f}%" if total else "0%"
        self.stats["cached_entries"] = len(self.cache)
        
        
# --- Monitoring
import logging, json, time
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level":     record.levelname,
            "message":   record.getMessage(),
            "module":    record.module,
            "function":  record.funcName,
        }
        
        if hasattr(record, "extra_data"):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)

class MetricsCollector:
    def __init__(self):
        self._request_total = 0
        self._errors_total  = 0
        self._latency_sum   = 0.0
        self._latency_count = 0
        self._tokens_input  = 0
        self._tokens_output = 0
        self._cache_hits    = 0
        self._cache_misses  = 0
    
    def record_request(
        self,
        latency_ms:    float,
        input_tokens:  int,
        output_tokens: int,
        error:         bool = False,
        cache_hit:     bool = False,
    ):
        self._request_total  += 1
        self._latency_sum    += latency_ms
        self._latency_count  += 1
        self._tokens_input   += input_tokens
        self._tokens_output  += output_tokens
        
        if error:     self._errors_total += 1
        if cache_hit: self._cache_hits   += 1
        else:         self._cache_misses += 1
    
    def get_summary(self) -> dict:
        avg_latency = (
            self._latency_sum / self._latency_count
            if self._latency_count > 0 else 0
        )
        error_rate = (
            self._errors_total / self._request_total
            if self._request_total > 0 else 0
        )
        total_cache = self._cache_hits + self._cache_misses
        cache_hit_rate = self._cache_hits / total_cache if total_cache > 0 else 0

        return {
            "total_requests":      self._request_total,
            "total_errors":        self._errors_total,
            "error_rate":          f"{error_rate:.2%}",
            "avg_latency_ms":      round(avg_latency, 2),
            "cache_hit_rate":      f"{cache_hit_rate:.2%}",
            "total_input_tokens":  self._tokens_input,
            "total_output_tokens": self._tokens_output,
        }
        
def get_logger(name: str = "production-api") -> logging.Logger:
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        
    return logger

class RequestTimer():
    def __init__(self, metrics: MetricsCollector, logger: logging.Logger):
        self.metrics = metrics
        self.logger  = logger
        self._start: float | None = None
        
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.perf_counter() - self._start) * 1000
        
        self.last_latency_ms = latency_ms
        is_error = exc_type is not None
        
        self.metrics.record_request(
            latency_ms      = latency_ms, 
            input_tokens    = 0, 
            output_tokens   = 0,
            error           = is_error
        )
        self.logger.info(
            "request_completed",
            extra={"extra_data": {"latency_ms": round(latency_ms, 2), "error": is_error}},
        )
        
        return False
    
    def __call__(self, func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper
    
from typing import Optional
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages:   Annotated[list[BaseMessage], add_messages]
    error:      Optional[str]
    retry_count: int
    model_used:  int
    
    
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import GoogleGenerativeAIEmbeddings

class ProductionAgent:
    def __init__(self):
        settings = get_settings()
        self.max_retries = settings.max_retries
        self.graph       = self._build_graph()
        
        self.primary_llm = ChatAnthropic(
            model       = settings.primary_model, 
            temperature = 0,
            timeout     = 30,
            max_retries = 0     # Handle retries ourself
        )
        
        self.fallback_llm = ChatAnthropic(
            model       = settings.fallback_model,
            temperature = 0,
            timeout     = 30,
            max_retries = 0    
        )
    
    def _build_graph(self):
        def process_message(state: AgentState) -> dict:
            try: 
                res = self.primary_llm.invoke(state["messages"])
                return {
                    "messages": [res],
                    "error": None,
                    "model_used": "primary",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": "",
                }
        
        def try_fallback(state: AgentState) -> dict:
            try: 
                res = self.fallback_llm.invoke(state["messages"])
                return {
                    "messages": [res],
                    "error": None,
                    "model_used": "fallback",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "model_used": "",
                }
        
        def handle_error(state: AgentState):
            return {
                "messages": [AIMessage(content=("Service temporarily unavailable. Please try again.")),],
                "model_used": "error_handler",
            }
        
        def route_after_process(state: AgentState) -> str:
            if state.get('error') is None: return "done"
            elif state.get('retry_count') < self.max_retries: return "fallback"
            else: return "error"
            
        def route_after_fallback(state: AgentState) -> str:
            if state.get('error') is None: return "done"
            else: return "error"
        
        graph = StateGraph(AgentState)

        graph.add_node("process",   process_message)
        graph.add_node("fallback",  try_fallback)
        graph.add_node("error",     handle_error)

        # Entry routing
        graph.add_edge(START, "process")
        graph.add_conditional_edges(  
            "process", route_after_process,
            {"done": END, "fallback": "fallback", "error": "error"}
        )

        graph.add_conditional_edges(
            "fallback", route_after_fallback, 
            {"done": END, "error": "error"}
        )
        graph.add_edge("error",   END)

        return graph.compile()

    @traceable(run_type="chain", name="production_agent_invoke")
    def invoke(self, messages: str) -> dict:
        res = self.graph.invoke({
            "messages":     [HumanMessage(content=messages)], 
            "error":        None,
            "retry_count":  0,
            "model_used":   "",
        })
        
        return {
            "response": res["messages"][-1].content,
            "model_used": res.get("model_used", "unknown"),
            "error": res.get("error"),
        }
        
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse 

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

logger = get_logger()

# --- Lifespan - Startup / Shutdown
async def lifespan(app: FastAPI):
    settings = get_settings()
    
    logger.info("Starting production agent ...", extra={
        "extra_data": {
            "environment": settings.app_env,
            "primary_model": settings.primary_model,
            "tracing_enabled": settings.langchain_tracing_v2,
            
        }
    })
    
    # Initializing components
    app.state.security = SecurityPipeline()
    app.state.cache    = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    app.state.metrics  = MetricsCollector()
    app.state.agent    = ProductionAgent()
    
    logger.info("All components initialized - Ready to serve requests.")
    
    yield   # App is running
    
    # Shutdown
    logger.info("Shutting down ...", extra={"extra_data": app.state.metrics.get_summary()})

# --- Rate Limiter Setup
limiter = Limiter(key_func=get_remote_address)

# --- Fast API app
app = FastAPI(
    title       = "Production LangGraph API",
    description = "A production ready chat API with security, caching and observability",
    version     = "1.0.0",
    lifespan    = lifespan,
)
app.state.limiter = limiter

# --- Exception Handlers
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.warning("Rate limit exceeded", extra={
        "extra_data": {"client_ip": get_remote_address(request)}
    })
    return JSONResponse(
        status_code=429,
        content={"error": "Too many requests. Please slow down."}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", extra={
        "extra_data": {"error": str(exc)}
    })
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )
    
# --- Endpoints

@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(run_type="chain", name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    '''
        Main chat endpoint - Flow:
        1. Security check (injection + PII masking)
        2. Cache lookup
        3. LangGraph agent invoke (if cache miss)
        4. Output validation
        5. Cache store
        6. Return update
    '''
    
    with RequestTimer(app.state.metrics, logger) as timer:
        security_notes = []
        
        # >>> 1. Security check
        is_allowed, cleaned, notes = app.state.security.check_input(body.message)
        security_notes.extend(notes)
        
        if not is_allowed:
            logger.warning("Request blocked by security policy", extra={
                "extra_data": {
                    "reason": notes,
                    "thread_id": body.thread_id,
                }
            })
            
            app.state.metrics.record_request(latency_ms=0, input_tokens=0, output_tokens=0, error=True)
            raise HTTPException(status_code=400, detail="Request blocked by security policy")
        
        # >>> 2. Cache lookup
        cached_response = app.state.cache.get(cleaned)
        
        if cached_response is not None:
            app.state.metrics.record_request(latency_ms=0, input_tokens=0, output_tokens=0, cache_hit=True)
            logger.info("Cache hit", extra={
                "extra_data": {"thread_id": body.thread_id,}
            })
            return ChatResponse(
                response    = cached_response,
                thread_id   = body.thread_id,
                model_used  = "cache",
                cached      = True,
                processing_time_ms = 0,
            )
        
        # >>> 3. Invoke LangGraph Agent
        try:
            res = app.state.agent.invoke(cleaned)
        except Exception as e:
            logger.error(f"LangGraph agent invoke failed: {e}", extra={
                "extra_data": {
                    "thread_id": body.thread_id,
                    "error":     str(e),
                }
            })
            app.state.metrics.record_request(latency_ms=0, input_tokens=0, output_tokens=0, error=True)
            raise HTTPException(status_code=500, detail="An error occured while processing your request!")
        
        result_text = res["response"]
        model_used  = res["model_used"]        
        
        # >>> 4. Output validation
        validate_reponse, output_warning = app.state.security.check_output(result_text)
        security_notes.extend(output_warning)
        
        # >>> 5. Cache store
        if validate_reponse:
            app.state.cache.set(cleaned, validate_reponse)
    
    # >>> 6. Log & Record Updates
    input_tokens  = int(len(cleaned.split()) * 1.3)
    output_tokens = int(len(validate_reponse.split()) * 1.3)
    
    app.state.metrics.record_request(
        latency_ms    = timer.last_latency_ms, 
        input_tokens  = input_tokens,
        output_tokens = output_tokens,
        cache_hit     = False
    )
    
    if security_notes:
        logger.info("Security notes", extra={
            "extra_data": {
                "notes" : security_notes,
                "thread_id": body.thread_id
            }
        })
    
    return ChatResponse(
        response    = validate_reponse,
        thread_id   = body.thread_id,
        model_used  = model_used,
        cached      = False,
        processing_time_ms = round(timer.last_latency_ms, 2)
    )
    
@app.get("/health", response_model=HealthResponse)
async def health():
    # Health check for Docker / Kubernetes
    settings = get_settings()
    
    checks = {
        "agent":    app.state.agent is not None,
        "security": app.state.security is not None,
        "cache":    app.state.cache is not None,
    }
    
    all_healthy = all(checks.values())
    
    return HealthResponse(
        status = "healthy" if all_healthy else "unhealthy",
        environment = settings.app_env,
        checks = checks
    )

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    summary = app.state.metrics.get_summary()
    return MetricsResponse(**summary)

@app.get("/cache/stats")
async def get_stats():
    return app.state.cache.stats