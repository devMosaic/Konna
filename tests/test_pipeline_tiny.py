from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from konna_embed.config import get_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _run(args, cwd: Path) -> str:
    proc = subprocess.run(
        [sys.executable, *[str(a) for a in args]],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"command failed: {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


@pytest.mark.slow
def test_tiny_end_to_end_pipeline(tmp_path):
    cfg = get_config("tiny")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    corpus = [
        "kanikonna is a golden shower tree",
        "konna embed produces tiny embeddings",
        "hello world this is a tokenizer smoke test",
        "positive document text about kanikonna",
        "negative passage about something else",
        "second query needs another document",
    ]
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("\n".join(corpus) + "\n", encoding="utf-8")
    rows = [
        {
            "id": "1",
            "query": "kanikonna golden tree",
            "positive": "positive document text about kanikonna",
            "negatives": ["negative passage about something else"],
            "license": "MIT",
            "task": "retrieval",
            "teacher_q": [0.1] * 8,
            "teacher_pos": [0.2] * 8,
            "teacher_negs": [[0.3] * 8],
            "reranker_pos": 1.5,
            "reranker_negs": [-0.5],
        },
        {
            "id": "2",
            "query": "tiny embeddings test",
            "positive": "konna embed produces tiny embeddings",
            "negatives": ["unrelated text here"],
            "license": "apache-2.0",
            "task": "retrieval",
            "teacher_q": [0.4] * 8,
            "teacher_pos": [0.5] * 8,
            "teacher_negs": [[0.6] * 8],
            "reranker_pos": 1.0,
            "reranker_negs": [0.2],
        },
    ]
    data_path = tmp_path / "train.jsonl"
    data_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "query": "kanikonna golden tree",
                "passages": [
                    "positive document text about kanikonna",
                    "negative passage about something else",
                ],
                "qrels": [0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    calib_path = tmp_path / "calib.txt"
    calib_path.write_text(
        "kanikonna golden tree\nhello world\nsecond query\n", encoding="utf-8"
    )
    parity_path = tmp_path / "parity_texts.txt"
    parity_path.write_text("kanikonna golden tree\nhello world\n", encoding="utf-8")

    _run(
        [
            SCRIPTS / "train_tokenizer.py",
            corpus_path,
            "--out",
            tmp_path / "tokenizer.json",
            "--vocab-size",
            cfg.vocab_size,
            "--min-frequency",
            "1",
        ],
        tmp_path,
    )
    tok_path = tmp_path / "tokenizer.json"
    assert tok_path.exists()

    prep_out = _run(
        [
            SCRIPTS / "prepare_data.py",
            "--input",
            data_path,
            "--output",
            tmp_path / "clean.jsonl",
            "--filter-negatives",
            "--stats",
        ],
        tmp_path,
    )
    assert "kept=2" in prep_out

    common = [
        "--config-json",
        config_path,
        "--tokenizer",
        tok_path,
        "--data",
        data_path,
        "--batch-size",
        "2",
        "--epochs",
        "1",
        "--total-steps",
        "1",
        "--warmup-steps",
        "1",
        "--max-length",
        "32",
        "--teacher-dim",
        "8",
        "--save-every",
        "1",
        "--log-every",
        "1",
        "--require-teachers",
        "--device",
        "cpu",
    ]
    prev = None
    for stage, nneg in (("s1", "0"), ("s2", "1"), ("s3", "1")):
        args = [
            SCRIPTS / "train_student.py",
            "--stage",
            stage,
            *common,
            "--num-hard-negatives",
            nneg,
            "--output-dir",
            tmp_path / stage,
        ]
        if prev is not None:
            args += ["--init-from", prev]
        _run(args, tmp_path)
        prev = tmp_path / stage / "last.pt"
        assert prev.exists()

    merged = tmp_path / "s3" / "merged.pt"
    _run(
        [
            SCRIPTS / "merge_checkpoints.py",
            tmp_path / "s3" / "checkpoint-0000001.pt",
            prev,
            "--out",
            merged,
        ],
        tmp_path,
    )
    assert merged.exists()

    calibrated = tmp_path / "s3" / "calibrated.pt"
    _run(
        [
            SCRIPTS / "calibrate_qat.py",
            "--checkpoint",
            merged,
            "--tokenizer",
            tok_path,
            "--texts",
            calib_path,
            "--out",
            calibrated,
            "--batch-size",
            "2",
            "--max-length",
            "32",
            "--device",
            "cpu",
        ],
        tmp_path,
    )
    assert calibrated.exists()

    eval_out = _run(
        [
            SCRIPTS / "evaluate_model.py",
            "--checkpoint",
            calibrated,
            "--tokenizer",
            tok_path,
            "--dataset",
            eval_path,
            "--topk",
            "1,2",
            "--qat-modes",
            "none,int8,binary",
            "--weight-qat",
            "int8",
            "--corpus-mode",
            "per-record",
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ],
        tmp_path,
    )
    eval_report = json.loads(eval_out)
    assert eval_report["_summary"]["queries"] == 1.0
    for mode in ("none", "int8", "binary"):
        assert "nDCG@1" in eval_report[mode]

    konna_path = tmp_path / "dist" / "tiny.konna"
    _run(
        [
            SCRIPTS / "export_konna.py",
            "--checkpoint",
            calibrated,
            "--tokenizer",
            tok_path,
            "--out",
            konna_path,
            "--fusion-weights",
            "0.5,0.2,0.3",
        ],
        tmp_path,
    )
    assert konna_path.exists()

    parity_out = _run(
        [
            SCRIPTS / "parity_test.py",
            "--checkpoint",
            calibrated,
            "--tokenizer",
            tok_path,
            "--konna",
            konna_path,
            "--texts",
            parity_path,
            "--atol",
            "1e-5",
        ],
        tmp_path,
    )
    report = json.loads(parity_out)
    assert report["passed"] is True
    assert report["tokenizer_mismatched_tasks"] == 0
    assert report["max_abs_diff"] <= 1e-5
