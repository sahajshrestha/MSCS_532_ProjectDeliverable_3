# Optimized Search Engine Benchmark

This project implements an optimized search engine with an inverted index and a trie-based autocomplete feature. It includes a benchmarking suite to measure indexing time, memory usage, and search/autocomplete latency on synthetic datasets of increasing size.

---

## Features

- Document parsing with stopword removal (using NLTK).
- Inverted index using `SortedSet` for efficient posting lists.
- Trie data structure for fast autocomplete.
- Synthetic dataset generator for scalability testing.
- Benchmarking and profiling of indexing, search, and autocomplete.
- Visualization of performance metrics using matplotlib.

---

## Requirements

- Python 3.7 or higher

---

## Dependencies

Install the required Python packages using pip:

```bash
pip install nltk sortedcontainers matplotlib memory_profiler

import nltk
nltk.download('stopwords')

python search_engine_benchmark.py
