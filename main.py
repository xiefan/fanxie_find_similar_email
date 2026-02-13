import logging
import random
from pathlib import Path
from email_encoder import EmailEncoder

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
SAMPLE_SIZE = 100
NEW_SAMPLE_SIZE = 100
TOP_K = 5
THRESHOLD = 3
EMAIL_DIR = Path("email")
SAMPLING_DIR = Path("email_sampling")
CACHE_PATH = "cache.pt"

def main():
    encoder = EmailEncoder(cache_path=CACHE_PATH)

    # Step 1 — Load or build seed cache
    cache_loaded = encoder.load_cache()
    if cache_loaded and len(encoder.labels) > 0:
        logger.info("Seed cache already exists, skipping re-encoding.")
    else:
        logger.info("Building seed cache from email_sampling/...")
        seed_emails = sorted(SAMPLING_DIR.glob("*.eml"))[:SAMPLE_SIZE]
        seed_paths = [str(p) for p in seed_emails]

        for path in seed_paths:
            encoder.encode(path)

        # Randomly assign 50/50 phishing/benign labels
        random.seed(SEED)
        shuffled = list(seed_paths)
        random.shuffle(shuffled)
        for i, path in enumerate(shuffled):
            encoder.labels[path] = "phishing" if i < len(shuffled) // 2 else "benign"

        phishing_count = sum(1 for l in encoder.labels.values() if l == "phishing")
        benign_count = sum(1 for l in encoder.labels.values() if l == "benign")
        logger.info(f"Seed labels assigned: {phishing_count} phishing, {benign_count} benign")

    # Step 2 — Select new emails not already labeled
    all_emails = sorted(EMAIL_DIR.glob("*.eml"))
    labeled_names = {Path(p).name for p in encoder.labels}
    unlabeled = [e for e in all_emails if e.name not in labeled_names]

    random.seed(SEED)
    new_emails = random.sample(unlabeled, min(NEW_SAMPLE_SIZE, len(unlabeled)))

    # Step 3 — Classify new emails (growing cache)
    logger.info(f"Classifying {len(new_emails)} new emails...")
    classifications = []
    for eml in new_emails:
        path = str(eml)
        label = encoder.classify(path, top_k=TOP_K, threshold=THRESHOLD)
        classifications.append((eml.name, label))

    # Step 4 — Save cache
    encoder.save_cache()

    # Step 5 — Report
    print(f"\n{'='*50}")
    print(f"Classification Results ({len(classifications)} emails)")
    print(f"{'='*50}")
    for name, label in classifications:
        print(f"  {name:40s} {label}")

    new_phishing = sum(1 for _, l in classifications if l == "phishing")
    new_benign = sum(1 for _, l in classifications if l == "benign")
    print(f"\nSummary: {new_phishing} phishing, {new_benign} benign")

if __name__ == "__main__":
    main()
