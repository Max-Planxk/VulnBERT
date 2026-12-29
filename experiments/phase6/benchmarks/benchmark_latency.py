"""Inference latency and resource benchmark for VulnBERT Phase 6 service.

Measures:
1. Cold start model load times.
2. First-request (cold) inference latency.
3. Warm inference latency distributions (Mean, Median, Std, P95, P99).
4. GPU VRAM and system memory utilization across backends.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from app.core.config import settings
from app.services.inference import inference_service
from app.services.model_loader import model_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark")

SAMPLE_SNIPPETS = {
    "short_function": (
        "def authenticate(username, password):\n"
        "    if not username or not password:\n"
        "        return False\n"
        "    return check_db(username, password)\n"
    ),
    "medium_function": (
        "import os\n"
        "import subprocess\n\n"
        "def execute_pipeline(stage_name, command_args, working_dir):\n"
        "    if not os.path.exists(working_dir):\n"
        "        raise FileNotFoundError(f'Directory {working_dir} does not exist')\n"
        "    \n"
        "    full_command = ['/usr/bin/tool', stage_name] + command_args\n"
        "    try:\n"
        "        result = subprocess.run(\n"
        "            full_command,\n"
        "            cwd=working_dir,\n"
        "            capture_output=True,\n"
        "            text=True,\n"
        "            check=True\n"
        "        )\n"
        "        return result.stdout\n"
        "    except subprocess.CalledProcessError as err:\n"
        "        logger.error('Pipeline failed: %s', err)\n"
        "        return None\n"
    ),
}


def measure_model_latencies(
    model_name: str,
    iterations: int = 20,
) -> Dict[str, Any]:
    """Measure cold and warm inference latencies for a model backend."""
    logger.info("Benchmarking model: %s (%d iterations)...", model_name, iterations)

    results: Dict[str, Any] = {}

    for snippet_name, code in SAMPLE_SNIPPETS.items():
        # First request (Cold)
        t0 = time.perf_counter()
        resp_cold = inference_service.predict(code, model_name)
        cold_lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Warm requests
        warm_times = []
        for _ in range(iterations):
            t_start = time.perf_counter()
            _ = inference_service.predict(code, model_name)
            t_end = time.perf_counter()
            warm_times.append((t_end - t_start) * 1000.0)

        warm_arr = np.asarray(warm_times)
        results[snippet_name] = {
            "cold_latency_ms": cold_lat_ms,
            "warm_mean_ms": round(float(np.mean(warm_arr)), 2),
            "warm_median_ms": round(float(np.median(warm_arr)), 2),
            "warm_std_ms": round(float(np.std(warm_arr)), 2),
            "warm_min_ms": round(float(np.min(warm_arr)), 2),
            "warm_max_ms": round(float(np.max(warm_arr)), 2),
            "warm_p95_ms": round(float(np.percentile(warm_arr, 95)), 2),
            "warm_p99_ms": round(float(np.percentile(warm_arr, 99)), 2),
            "sample_prediction": resp_cold.label,
            "sample_score": resp_cold.score,
        }

    return results


def run_benchmark(output_dir: str = "experiments/phase6") -> Dict[str, Any]:
    """Run full benchmarking suite and persist results."""
    out_path = Path(output_dir)
    bench_dir = out_path / "benchmarks"
    reports_dir = out_path / "reports"
    manifests_dir = out_path / "manifests"

    for d in [bench_dir, reports_dir, manifests_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Environment & Hardware Metadata
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    gpu_mem_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else 0.0
    )

    env_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "platform": platform.platform(),
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "total_vram_gb": gpu_mem_total,
    }

    # 2. Model Load Times
    logger.info("Measuring model cold load times...")
    load_times = {}

    t0 = time.perf_counter()
    model_registry.load_models(force_reload=True)
    total_load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    load_times["total_registry_load_ms"] = total_load_time_ms

    # 3. Model Inference Latencies
    benchmark_data: Dict[str, Any] = {
        "environment": env_info,
        "load_times": load_times,
        "models": {},
    }

    if cuda_avail:
        torch.cuda.reset_peak_memory_stats()

    for m_name in model_registry.get_loaded_models():
        latencies = measure_model_latencies(m_name, iterations=20)
        vram_mb = 0.0
        if cuda_avail:
            vram_mb = round(torch.cuda.memory_allocated() / (1024**2), 2)
        benchmark_data["models"][m_name] = {
            "latencies": latencies,
            "allocated_vram_mb": vram_mb,
        }

    # Save benchmark JSON
    json_path = bench_dir / "latency_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)
    logger.info("Saved latency benchmark to %s", json_path)

    # Generate engineering summary report
    summary_report = {
        "phase": "Phase 6: System Packaging & REST API Integration",
        "benchmark_timestamp": env_info["timestamp"],
        "device": device_name,
        "summary": {
            m: {
                "short_warm_mean_ms": benchmark_data["models"][m]["latencies"]["short_function"]["warm_mean_ms"],
                "medium_warm_mean_ms": benchmark_data["models"][m]["latencies"]["medium_function"]["warm_mean_ms"],
                "vram_mb": benchmark_data["models"][m]["allocated_vram_mb"],
            }
            for m in benchmark_data["models"]
        },
    }
    with open(reports_dir / "phase6_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    # Generate Phase 6 Manifest
    manifest = {
        "phase": "Phase 6: System Packaging & REST API Integration",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": env_info,
        "api_endpoints": [
            {"path": "/health", "method": "GET", "description": "Service health and runtime status"},
            {"path": "/models", "method": "GET", "description": "Supported inference backends catalog"},
            {"path": "/predict", "method": "POST", "description": "Single-model vulnerability detection"},
            {"path": "/predict/all", "method": "POST", "description": "Multi-model comparative vulnerability detection"},
        ],
        "models_integrated": {
            "codebert": {
                "phase": "Phase 5",
                "paradigm": "Semantic Transformer",
                "path": settings.CODEBERT_CHECKPOINT,
                "score_type": "model_probability",
            },
            "structural_rf": {
                "phase": "Phase 4",
                "paradigm": "Structural Fusion",
                "path": settings.STRUCTURAL_RF_MODEL,
                "score_type": "model_probability",
            },
            "tfidf_svm": {
                "phase": "Phase 3",
                "paradigm": "Lexical Baseline",
                "path": settings.TFIDF_SVM_MODEL,
                "score_type": "decision_margin",
            },
        },
        "artifacts": {
            "benchmark_json": str(json_path),
            "summary_json": str(reports_dir / "phase6_summary.json"),
        },
        "performance_snapshot": summary_report["summary"],
    }
    with open(manifests_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Saved Phase 6 manifest to %s", manifests_dir / "manifest.json")
    return manifest


if __name__ == "__main__":
    run_benchmark()
