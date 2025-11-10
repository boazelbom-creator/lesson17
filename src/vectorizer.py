"""
Text Vectorization Module

Converts sentences to numerical vectors using Word2Vec embeddings.
"""

import numpy as np
from typing import List
from gensim.models import Word2Vec
import re


def tokenize_sentences(sentences: List[str]) -> List[List[str]]:
    """
    Tokenize sentences into words.

    Args:
        sentences: List of sentence strings

    Returns:
        List of tokenized sentences (list of words)
    """
    tokenized = []

    for sentence in sentences:
        # Convert to lowercase
        sentence = sentence.lower()

        # Remove punctuation and special characters
        sentence = re.sub(r'[^\w\s]', '', sentence)

        # Split into words
        words = sentence.split()

        # Filter out empty strings
        words = [w for w in words if w]

        tokenized.append(words)

    return tokenized


def train_word2vec(
    tokenized_sentences: List[List[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    workers: int = 4,
    sg: int = 0,
    epochs: int = 100,
    seed: int = 42
) -> Word2Vec:
    """
    Train Word2Vec model on tokenized corpus.

    Args:
        tokenized_sentences: List of tokenized sentences
        vector_size: Dimensionality of word vectors (default: 100)
        window: Maximum distance between current and predicted word (default: 5)
        min_count: Ignores words with frequency lower than this (default: 1)
        workers: Number of worker threads (default: 4)
        sg: Training algorithm: 0=CBOW, 1=skip-gram (default: 0)
        epochs: Number of training iterations (default: 100)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        Trained Word2Vec model
    """
    print(f"  Training Word2Vec model...")
    print(f"    Vector size: {vector_size}")
    print(f"    Window: {window}")
    print(f"    Algorithm: {'CBOW' if sg == 0 else 'Skip-gram'}")
    print(f"    Epochs: {epochs}")

    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
        epochs=epochs,
        seed=seed
    )

    vocab_size = len(model.wv)
    print(f"    Vocabulary size: {vocab_size}")

    return model


def sentence_to_vector(
    sentence_tokens: List[str],
    model: Word2Vec
) -> np.ndarray:
    """
    Convert tokenized sentence to vector by averaging word embeddings.

    Args:
        sentence_tokens: List of words in the sentence
        model: Trained Word2Vec model

    Returns:
        Sentence vector (averaged word vectors)
    """
    vectors = []

    for word in sentence_tokens:
        if word in model.wv:
            vectors.append(model.wv[word])

    # If no words found in vocabulary, return zero vector
    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    # Return mean of word vectors
    return np.mean(vectors, axis=0)


def vectorize_all_sentences(
    sentences: List[str],
    vector_size: int = 100,
    window: int = 5,
    epochs: int = 100,
    seed: int = 42
) -> np.ndarray:
    """
    Complete vectorization pipeline: tokenize, train Word2Vec, generate vectors.

    Args:
        sentences: List of sentence strings
        vector_size: Word2Vec embedding dimension (default: 100)
        window: Word2Vec context window (default: 5)
        epochs: Word2Vec training iterations (default: 100)
        seed: Random seed (default: 42)

    Returns:
        Matrix of sentence vectors, shape (n_sentences, vector_size)
    """
    # Step 1: Tokenize
    print("  Tokenizing sentences...")
    tokenized = tokenize_sentences(sentences)
    print(f"    Tokenized {len(tokenized)} sentences")

    # Step 2: Train Word2Vec
    model = train_word2vec(
        tokenized,
        vector_size=vector_size,
        window=window,
        epochs=epochs,
        seed=seed
    )

    # Step 3: Generate sentence vectors
    print("  Generating sentence vectors...")
    vectors = []
    for tokens in tokenized:
        vec = sentence_to_vector(tokens, model)
        vectors.append(vec)

    # Convert to numpy array
    X = np.array(vectors)

    print(f"    Generated vector matrix of shape {X.shape}")

    # Validation
    assert X.shape == (len(sentences), vector_size), \
        f"Expected shape ({len(sentences)}, {vector_size}), got {X.shape}"

    assert not np.any(np.isnan(X)), "NaN values detected in vectors"
    assert np.all(np.isfinite(X)), "Infinite values detected in vectors"

    return X


if __name__ == "__main__":
    # Test the vectorizer
    print("Testing vectorizer...")

    # Sample sentences
    sample_sentences = [
        "The dog runs in the park",
        "The cat sleeps on the sofa",
        "Fish swim in the ocean"
    ]

    try:
        # Test tokenization
        tokenized = tokenize_sentences(sample_sentences)
        print(f"✓ Tokenized {len(tokenized)} sentences")
        print(f"  Example: '{sample_sentences[0]}' -> {tokenized[0]}")

        # Test vectorization
        X = vectorize_all_sentences(sample_sentences, vector_size=50, epochs=50)
        print(f"✓ Generated vectors of shape {X.shape}")
        print(f"  Mean: {X.mean():.4f}, Std: {X.std():.4f}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
