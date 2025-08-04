import re
import time
import random
import string
import tracemalloc
import matplotlib.pyplot as plt
from functools import lru_cache
from nltk.corpus import stopwords
from sortedcontainers import SortedSet
from concurrent.futures import ThreadPoolExecutor


# -------------- Document Parser with caching --------------

class DocumentParser:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    @lru_cache(maxsize=1024)
    def parse(self, text):
        words = re.findall(r'\b[a-z]+\b', text.lower())
        return [w for w in words if w not in self.stop_words]


# -------------- Optimized Inverted Index with SortedSet --------------

class InvertedIndex:
    def __init__(self):
        self.index = {}

    def add(self, word, doc_id):
        if word not in self.index:
            self.index[word] = SortedSet()
        self.index[word].add(doc_id)

    def search(self, word):
        return list(self.index.get(word, []))


# -------------- Array-based Trie Node for fixed alphabets --------------

class TrieNode:
    __slots__ = ['children', 'is_end']

    def __init__(self):
        # 26 lowercase letters
        self.children = [None] * 26
        self.is_end = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def _char_to_index(self, ch):
        return ord(ch) - ord('a')

    def insert(self, word):
        node = self.root
        for ch in word:
            idx = self._char_to_index(ch)
            if node.children[idx] is None:
                node.children[idx] = TrieNode()
            node = node.children[idx]
        node.is_end = True

    def starts_with(self, prefix):
        node = self.root
        for ch in prefix:
            idx = self._char_to_index(ch)
            if node.children[idx] is None:
                return []
            node = node.children[idx]

        results = []
        # Parallel DFS with ThreadPoolExecutor
        with ThreadPoolExecutor() as executor:
            self._dfs_parallel(node, prefix, results, executor)
        return results

    def _dfs_parallel(self, node, prefix, results, executor):
        # Helper to submit DFS tasks concurrently
        if node.is_end:
            results.append(prefix)

        futures = []
        for i, child in enumerate(node.children):
            if child is not None:
                ch = chr(i + ord('a'))
                # Submit a new DFS task
                futures.append(executor.submit(self._dfs_serial, child, prefix + ch))

        for future in futures:
            results.extend(future.result())

    def _dfs_serial(self, node, prefix):
        found = []
        if node.is_end:
            found.append(prefix)
        for i, child in enumerate(node.children):
            if child is not None:
                ch = chr(i + ord('a'))
                found.extend(self._dfs_serial(child, prefix + ch))
        return found


# -------------- Search Engine integrating the components --------------

class SearchEngine:
    def __init__(self):
        self.parser = DocumentParser()
        self.index = InvertedIndex()
        self.trie = Trie()

    def add_document(self, doc_id, text):
        words = self.parser.parse(text)
        for word in words:
            self.index.add(word, doc_id)
            self.trie.insert(word)

    def add_documents_batch(self, documents):
        for doc_id, text in documents.items():
            self.add_document(doc_id, text)

    def search(self, query):
        words = self.parser.parse(query)
        results = set()
        for word in words:
            postings = self.index.search(word)
            results.update(postings)
        return sorted(results)

    def autocomplete(self, prefix):
        prefix = prefix.lower()
        return self.trie.starts_with(prefix)


# -------------- Synthetic Dataset Generator --------------

def generate_random_word(min_len=3, max_len=10):
    length = random.randint(min_len, max_len)
    return ''.join(random.choices(string.ascii_lowercase, k=length))


def generate_documents(num_docs, vocab_size=1000, words_per_doc=100):
    vocab = [generate_random_word() for _ in range(vocab_size)]
    documents = {}
    for doc_id in range(1, num_docs + 1):
        words = random.choices(vocab, k=words_per_doc)
        documents[doc_id] = ' '.join(words)
    return documents


# -------------- Benchmarking and Profiling --------------

def benchmark_indexing(engine, documents):
    start_time = time.time()
    tracemalloc.start()

    engine.add_documents_batch(documents)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    end_time = time.time()

    mem_mb = peak / (1024 * 1024)
    time_sec = end_time - start_time

    return time_sec, mem_mb


def benchmark_search(engine, queries):
    times = []
    for q in queries:
        start = time.time()
        _ = engine.search(q)
        times.append(time.time() - start)
    avg_time = sum(times) / len(times)
    return avg_time


def benchmark_autocomplete(engine, prefixes):
    times = []
    for p in prefixes:
        start = time.time()
        _ = engine.autocomplete(p)
        times.append(time.time() - start)
    avg_time = sum(times) / len(times)
    return avg_time


# -------------- Run Benchmark and Plot Results --------------

def run_scaling_tests():
    engine = SearchEngine()

    doc_sizes = [100, 500, 1000, 3000, 5000, 10000]
    indexing_times = []
    memory_usages = []
    search_times = []
    autocomplete_times = []

    # Sample queries and prefixes
    sample_queries = ["data", "python", "search", "engine", "random"]
    sample_prefixes = ["a", "se", "py", "ra", "da"]

    for n_docs in doc_sizes:
        print(f"\nIndexing {n_docs} documents...")
        docs = generate_documents(n_docs, vocab_size=2000, words_per_doc=50)

        # Recreate engine each time to reset
        engine = SearchEngine()

        time_sec, mem_mb = benchmark_indexing(engine, docs)
        indexing_times.append(time_sec)
        memory_usages.append(mem_mb)

        print(f"Indexing time: {time_sec:.2f}s, Peak memory: {mem_mb:.2f} MB")

        avg_search = benchmark_search(engine, sample_queries)
        search_times.append(avg_search)
        print(f"Average search time: {avg_search:.4f}s")

        avg_auto = benchmark_autocomplete(engine, sample_prefixes)
        autocomplete_times.append(avg_auto)
        print(f"Average autocomplete time: {avg_auto:.4f}s")

    # Plot results
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(doc_sizes, indexing_times, marker='o')
    plt.title('Indexing Time vs Number of Documents')
    plt.xlabel('Number of Documents')
    plt.ylabel('Time (seconds)')

    plt.subplot(2, 2, 2)
    plt.plot(doc_sizes, memory_usages, marker='o', color='orange')
    plt.title('Peak Memory Usage vs Number of Documents')
    plt.xlabel('Number of Documents')
    plt.ylabel('Memory (MB)')

    plt.subplot(2, 2, 3)
    plt.plot(doc_sizes, search_times, marker='o', color='green')
    plt.title('Average Search Query Time vs Number of Documents')
    plt.xlabel('Number of Documents')
    plt.ylabel('Time (seconds)')

    plt.subplot(2, 2, 4)
    plt.plot(doc_sizes, autocomplete_times, marker='o', color='red')
    plt.title('Average Autocomplete Time vs Number of Documents')
    plt.xlabel('Number of Documents')
    plt.ylabel('Time (seconds)')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Make sure NLTK stopwords are downloaded:
    import nltk
    nltk.download('stopwords')

    run_scaling_tests()
