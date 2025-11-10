"""
Data Loading Module

Loads behavioral sentences from lesson16 dataset.
"""

import json
from pathlib import Path
from typing import Tuple, List


def load_sentences(file_path: str) -> Tuple[List[str], List[str]]:
    """
    Load sentences from JSON file.

    Args:
        file_path: Path to training_sentences.json file

    Returns:
        Tuple of (sentences, categories) where:
            - sentences: List of 120 sentence strings
            - categories: List of 120 category labels (human, cat, dog, fish)

    Raises:
        FileNotFoundError: If the data file doesn't exist
        ValueError: If the data format is invalid or count is incorrect
    """
    # Check if file exists
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    # Load JSON data
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Validate data structure
    if not isinstance(data, list):
        raise ValueError("Expected JSON file to contain a list")

    if len(data) != 120:
        raise ValueError(f"Expected 120 sentences, got {len(data)}")

    # Extract text and category fields
    sentences = []
    categories = []

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} is not a dictionary")

        if 'text' not in item:
            raise ValueError(f"Item {i} missing 'text' field")

        if 'category' not in item:
            raise ValueError(f"Item {i} missing 'category' field")

        sentences.append(item['text'])
        categories.append(item['category'])

    # Validate categories
    unique_categories = set(categories)
    expected_categories = {'human', 'cat', 'dog', 'fish'}

    if unique_categories != expected_categories:
        raise ValueError(
            f"Expected categories {expected_categories}, "
            f"got {unique_categories}"
        )

    # Validate distribution (30 per category)
    from collections import Counter
    category_counts = Counter(categories)

    for cat in expected_categories:
        if category_counts[cat] != 30:
            raise ValueError(
                f"Expected 30 sentences per category, "
                f"got {category_counts[cat]} for '{cat}'"
            )

    return sentences, categories


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")

    try:
        sentences, categories = load_sentences("../lesson16/data/training_sentences.json")
        print(f"✓ Successfully loaded {len(sentences)} sentences")
        print(f"✓ Categories: {set(categories)}")
        print(f"\nFirst sentence: {sentences[0][:80]}...")
        print(f"Category: {categories[0]}")
    except Exception as e:
        print(f"✗ Error: {e}")
