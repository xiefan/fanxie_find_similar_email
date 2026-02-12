import logging
import random
import shutil
from pathlib import Path
from email_encoder import EmailEncoder

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
SAMPLE_SIZE = 100
TOP_K = 5
EMAIL_DIR = Path("email")
SAMPLING_DIR = Path("email_sampling")

def main():
    # 1. Gather all .eml files
    all_emails = sorted(EMAIL_DIR.glob("*.eml"))

    # 2. Sample 100 with fixed seed
    random.seed(SEED)
    sampled = random.sample(all_emails, SAMPLE_SIZE)

    # 3. Copy to email_sampling/
    SAMPLING_DIR.mkdir(exist_ok=True)
    for eml in sampled:
        shutil.copy2(eml, SAMPLING_DIR / eml.name)

    # 4. Pick a query email not in the sample
    sampled_set = set(sampled)
    query = EMAIL_DIR / "sample-113.eml"

    # 5. Encode all 100 sampled emails (cached in encoder.storage)
    encoder = EmailEncoder()
    sampled_paths = [str(SAMPLING_DIR / e.name) for e in sampled]
    for path in sampled_paths:
        encoder.encode(path)

    # 6. Find top 5 similar
    results = encoder.findSimilar(str(query), top_k=TOP_K, candidates=sampled_paths)

    # 7. Print results
    print(f"\nQuery: {query.name}")
    print(f"Top {TOP_K} similar emails from {SAMPLE_SIZE} sampled:")
    for path, score in results:
        print(f"  {Path(path).name}  (score: {score:.4f})")

if __name__ == "__main__":
    main()
