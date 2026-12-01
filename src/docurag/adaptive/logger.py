import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class AdaptiveDecisionLogger:
    def __init__(self, log_path: str = "logs/adaptive_decisions.jsonl"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        query: str,
        selected_k: int,
        retrieved_chunk_ids: List[str],
        response: str,
        abstained: bool,
        nli_passed: bool,
        latency_ms: float,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "selected_k": selected_k,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "response": response,
            "abstained": abstained,
            "nli_passed": nli_passed,
            "latency_ms": round(latency_ms, 2),
            "reward": reward,
            "metadata": metadata or {},
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record