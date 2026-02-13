import email
import logging
from email import policy
from html.parser import HTMLParser
from pathlib import Path

import torch
from transformers import T5EncoderModel, AutoTokenizer

logger = logging.getLogger(__name__)


class EmailEncoder:
    def __init__(self, model_name: str = "t5-small", cache_path: str = "cache.pt"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.embedding_dim = 512
        self.storage = {}
        self.labels = {}
        self.cache_path = cache_path
        self.load_encoder()

    def load_encoder(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = T5EncoderModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = self.model.config.d_model
        param_count = sum(p.numel() for p in self.model.parameters()) / 1e6
        logger.info(
            f"Model loaded: {self.model_name} | device={self.device} | "
            f"embedding_dim={self.embedding_dim} | params={param_count:.1f}M"
        )

    @staticmethod
    def _strip_html(html: str) -> str:
        pieces = []

        class _Parser(HTMLParser):
            def handle_data(self, data):
                pieces.append(data)

        _Parser().feed(html)
        return "".join(pieces)

    def _extract_text(self, eml_path: str) -> str:
        raw = Path(eml_path).read_bytes()
        msg = email.message_from_bytes(raw, policy=policy.default)

        subject = msg["subject"] or ""

        body_text = ""
        html_fallback = ""
        for part in msg.walk():
            ct = part.get_content_type()
            if ct == "text/plain" and not body_text:
                body_text = part.get_content()
            elif ct == "text/html" and not html_fallback:
                html_fallback = part.get_content()

        if not body_text and html_fallback:
            body_text = self._strip_html(html_fallback)

        return f"{subject}\n{body_text}".strip()

    def encode(self, eml_path: str) -> torch.Tensor:
        if eml_path in self.storage:
            return self.storage[eml_path]

        text = self._extract_text(eml_path)
        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=512, truncation=True, padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = self.model(**inputs)

        # Mean-pool over sequence length, then L2-normalize
        embedding = output.last_hidden_state.mean(dim=1).squeeze(0)
        embedding = embedding / embedding.norm()

        self.storage[eml_path] = embedding
        return embedding

    def findSimilar(self, eml_path: str, top_k: int = 5, candidates: list[str] | None = None) -> list:
        if eml_path not in self.storage:
            self.encode(eml_path)
        query = self.storage[eml_path]

        if candidates is not None:
            paths = [p for p in candidates if p != eml_path]
        else:
            paths = [p for p in self.storage if p != eml_path]
        if not paths:
            return []

        embeddings = torch.stack([self.storage[p] for p in paths])
        scores = torch.mv(embeddings, query)

        k = min(top_k, len(paths))
        top_scores, top_indices = scores.topk(k)

        return [(paths[i], top_scores[j].item()) for j, i in enumerate(top_indices.tolist())]

    def load_cache(self) -> bool:
        cache = Path(self.cache_path)
        if not cache.exists():
            return False
        data = torch.load(self.cache_path, weights_only=False)
        self.storage = {k: v.to(self.device) for k, v in data["storage"].items()}
        self.labels = data["labels"]
        logger.info(f"Cache loaded: {len(self.storage)} embeddings, {len(self.labels)} labels")
        return True

    def save_cache(self):
        storage_cpu = {k: v.cpu() for k, v in self.storage.items()}
        torch.save({"storage": storage_cpu, "labels": self.labels}, self.cache_path)
        logger.info(f"Cache saved to {self.cache_path}: {len(self.storage)} embeddings, {len(self.labels)} labels")

    def classify(self, eml_path: str, top_k: int = 5, threshold: int = 3) -> str:
        self.encode(eml_path)
        results = self.findSimilar(eml_path, top_k)
        phishing_count = sum(1 for path, _ in results if self.labels.get(path) == "phishing")
        label = "phishing" if phishing_count >= threshold else "benign"
        self.labels[eml_path] = label
        return label


