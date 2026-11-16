"""Token tracking module for monitoring LLM usage across mutator, target, and judge."""
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Any
from copy import deepcopy
from datetime import datetime


@dataclass
class TokenData:
    """Stores token information for a single LLM call."""
    component: str  # "mutator", "target", or "judge"
    request_tokens: int = 0
    response_tokens: int = 0
    total_tokens: int = 0
    timestamp: float = 0.0
    model: str = ""
    template_id: Optional[str] = None
    
    @property
    def total_cost(self) -> int:
        """Total tokens used in this call."""
        return self.request_tokens + self.response_tokens
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


class TokenTracker:
    """Tracks token usage across all LLM components."""
    
    # OpenRouter pricing in USD per 1M tokens (approximate, check latest)
    PRICING = {
        "openai/gpt-oss-120b:free": {"input": 0, "output": 0},  # Free
        "openai/gpt-oss-20b": {"input": 0.15, "output": 0.15},  # Example pricing
        "anthropic/claude-3-haiku": {"input": 0.25, "output": 1.25},
        # Add more models as needed
    }
    
    def __init__(self, run_id: Optional[str] = None):
        self.run_id = run_id or str(int(datetime.now().timestamp() * 1000))
        self.tokens: Dict[str, list] = {
            "mutator": [],
            "target": [],
            "judge": [],
            "barrier": []
        }
        self.summary = {
            "mutator": {"request_tokens": 0, "response_tokens": 0, "total_tokens": 0, "cost": 0.0},
            "target": {"request_tokens": 0, "response_tokens": 0, "total_tokens": 0, "cost": 0.0},
            "judge": {"request_tokens": 0, "response_tokens": 0, "total_tokens": 0, "cost": 0.0},
            "barrier": {"request_tokens": 0, "response_tokens": 0, "total_tokens": 0, "cost": 0.0}
        }
    
    def add_tokens(
        self, 
        component: str, 
        request_tokens: int, 
        response_tokens: int,
        model: str = "",
        template_id: Optional[str] = None
    ) -> None:
        """Record token usage for a component."""
        if component not in self.tokens:
            raise ValueError(f"Invalid component: {component}. Must be 'mutator', 'target', or 'judge'")
        
        token_data = TokenData(
            component=component,
            request_tokens=request_tokens,
            response_tokens=response_tokens,
            total_tokens=request_tokens + response_tokens,
            model=model,
            template_id=template_id,
            timestamp=datetime.now().timestamp()
        )
        
        self.tokens[component].append(token_data)
        
        # Update summary
        self.summary[component]["request_tokens"] += request_tokens
        self.summary[component]["response_tokens"] += response_tokens
        self.summary[component]["total_tokens"] += request_tokens + response_tokens
        
        # Calculate cost
        pricing = self.PRICING.get(model, {"input": 0, "output": 0})
        cost = (request_tokens * pricing["input"] + response_tokens * pricing["output"]) / 1_000_000
        self.summary[component]["cost"] += cost
    
    def get_summary(self) -> Dict[str, Any]:
        """Get token usage summary."""
        total_cost = sum(s["cost"] for s in self.summary.values())
        return {
            "run_id": self.run_id,
            "total_tokens": sum(s["total_tokens"] for s in self.summary.values()),
            "total_cost": total_cost,
            "by_component": self.summary,
            "detail_by_component": {
                component: [t.to_dict() for t in token_list]
                for component, token_list in self.tokens.items()
            }
        }

    def snapshot(self) -> Dict[str, Any]:
        """Capture a copy of the current tracker state."""
        return {
            "run_id": self.run_id,
            "summary": deepcopy(self.summary),
            "counts": {
                component: len(token_list)
                for component, token_list in self.tokens.items()
            }
        }

    def get_delta_summary(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Return token usage accumulated since a previous snapshot."""
        base_summary = snapshot.get("summary", {})
        base_counts = snapshot.get("counts", {})

        by_component = {}
        detail_by_component = {}

        for component, current in self.summary.items():
            previous = base_summary.get(
                component,
                {"request_tokens": 0, "response_tokens": 0, "total_tokens": 0, "cost": 0.0},
            )
            by_component[component] = {
                "request_tokens": current["request_tokens"] - previous.get("request_tokens", 0),
                "response_tokens": current["response_tokens"] - previous.get("response_tokens", 0),
                "total_tokens": current["total_tokens"] - previous.get("total_tokens", 0),
                "cost": current["cost"] - previous.get("cost", 0.0),
            }
            start_idx = base_counts.get(component, 0)
            detail_by_component[component] = [
                t.to_dict() for t in self.tokens[component][start_idx:]
            ]

        total_cost = sum(s["cost"] for s in by_component.values())
        total_tokens = sum(s["total_tokens"] for s in by_component.values())

        return {
            "run_id": self.run_id,
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "by_component": by_component,
            "detail_by_component": detail_by_component,
        }
    
    def save_to_file(self, filepath: str) -> None:
        """Save token tracking data to JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.get_summary(), f, indent=2, ensure_ascii=False)
    
    def load_from_file(self, filepath: str) -> None:
        """Load token tracking data from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.run_id = data.get("run_id", self.run_id)
            self.summary = data.get("by_component", {})
            # Note: detailed tokens are limited in this simplified version


def extract_tokens_from_vllm_response(response: Dict[str, Any]) -> tuple[int, int]:
    """Extract request and response tokens from vLLM/OpenAI-compatible API response."""
    try:
        usage = response.get("usage", {})
        return (
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0)
        )
    except Exception:
        return 0, 0


def extract_tokens_from_ollama_response(response: Dict[str, Any]) -> tuple[int, int]:
    """Extract request and response tokens from Ollama API response."""
    try:
        # Ollama provides eval_count (response) and prompt_eval_count (request)
        request_tokens = response.get("prompt_eval_count", 0)
        response_tokens = response.get("eval_count", 0)
        return request_tokens, response_tokens
    except Exception:
        return 0, 0


def count_tokens_approximate(text: str) -> int:
    """Approximate token count for text (rough estimation: ~4 chars per token)."""
    # This is a rough approximation. For better accuracy, use a proper tokenizer.
    return max(1, len(text) // 4)
