"""Optional multilingual cross-encoder backed by local ONNX artifacts."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

BGE_RERANKER = "bge-reranker-v2-m3-int8"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / ".rag_data" / "models" / BGE_RERANKER
PAIR_LIMIT = 512
BATCH_SIZE = 4


def reranker_dir() -> Path:
    return Path(os.getenv("LOCAL_RAG_RERANKER_DIR", str(DEFAULT_DIR))).expanduser()


def local_reranker_available() -> bool:
    directory = reranker_dir()
    return all((directory / name).is_file() for name in ("model_int8.onnx", "tokenizer.json"))


class LocalCrossEncoder:
    def __init__(self, directory: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all((directory / name).is_file() for name in ("model_int8.onnx", "tokenizer.json")):
            raise ValueError(f"Thiếu model ONNX hoặc tokenizer trong {directory}.")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        padding = self.tokenizer.token_to_id("<pad>")
        if padding is None:
            raise ValueError("Tokenizer không có token <pad>.")
        self.tokenizer.enable_padding(pad_id=padding, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=PAIR_LIMIT, strategy="only_second")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(directory / "model_int8.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise RuntimeError("Không thể mở model ONNX local.") from error
        self.inputs = {item.name for item in self.session.get_inputs()}

    def score(self, question: str, passages: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(passages), BATCH_SIZE):
            pairs = [(question, text) for text in passages[start : start + BATCH_SIZE]]
            try:
                entries = self.tokenizer.encode_batch(pairs)
            except Exception as error:
                raise ValueError("Không thể mã hóa cặp câu hỏi và đoạn văn cho reranker.") from error
            inputs = {
                name: np.asarray([getattr(item, field) for item in entries], dtype=np.int64)
                for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids"))
                if name in self.inputs
            }
            try:
                logits = np.asarray(self.session.run(None, inputs)[0]).reshape(-1)
            except Exception as error:
                raise RuntimeError("Reranker ONNX không chạy được suy luận.") from error
            if len(logits) != len(entries) or not np.isfinite(logits).all():
                raise ValueError("Reranker local trả điểm không hợp lệ.")
            scores.extend(map(float, logits))
        return scores


@lru_cache(maxsize=1)
def _load_cross_encoder(path: Path) -> LocalCrossEncoder:
    return LocalCrossEncoder(path)


def cross_encoder() -> LocalCrossEncoder:
    return _load_cross_encoder(reranker_dir().resolve())
