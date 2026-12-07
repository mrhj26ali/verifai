"""One-time download of external resources: NLTK WordNet and the enabled gensim word vectors."""
import nltk

from verifai.config import load_phase_config
from verifai.core.semantic.vectors import load_word_vectors


def main() -> None:
    cfg = load_phase_config()
    for pkg in ("wordnet", "omw-1.4"):
        nltk.download(pkg)
    emb = cfg["semantic"]["embeddings"]
    for name, spec in emb["models"].items():
        if spec.get("enabled") and spec["kind"] == "gensim":
            print(f"downloading {spec['model']} ...")
            load_word_vectors(name, spec, emb["cache_dir"])
    print("done (domain vectors are trained on first use and cached).")


if __name__ == "__main__":
    main()