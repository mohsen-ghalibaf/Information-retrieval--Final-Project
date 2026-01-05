import os
import re
import string
import math
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# 0. Library Checks
import nltk
try:
    nltk.download('punkt', quiet=True)
except:
    pass

try:
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize
    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False
    print("NLTK not available - using simple tokenization")

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    print("python-docx not available - Word files will be disabled")


# 1. Core Data Structure: Custom B+ Tree 
class BPlusNode:
    def __init__(self, leaf=False):
        self.leaf = leaf
        self.keys = []
        self.values = []
        self.children = []
        self.next = None  # Pointer to the next leaf (Exclusive to B+ Tree)

class BPlusTree:
    """
    B+ Tree Implementation
    - Data stored only in leaves
    - Leaves are linked (Linked List) for O(n) range traversal
    """
    def __init__(self, t=3):
        self.root = BPlusNode(leaf=True)
        self.t = t  # Minimum degree

    def search(self, key):
        """Standard search: Traverse down to leaf"""
        node = self.root
        while not node.leaf:
            i = 0
            while i < len(node.keys) and key >= node.keys[i]:
                i += 1
            node = node.children[i]
        
        # Now we are at the leaf, linear search
        for i, k in enumerate(node.keys):
            if k == key:
                return node.values[i]
        return None

    def insert(self, key, value):
        root = self.root
        # If root is full, creating a new root
        if len(root.keys) == (2 * self.t) - 1:
            new_root = BPlusNode(leaf=False)
            new_root.children.append(self.root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key, value)
        else:
            self._insert_non_full(root, key, value)

    def _insert_non_full(self, node, key, value):
        if node.leaf:
            # Insert into leaf
            i = len(node.keys) - 1
            node.keys.append(None)
            node.values.append(None)
            while i >= 0 and key < node.keys[i]:
                node.keys[i+1] = node.keys[i]
                node.values[i+1] = node.values[i]
                i -= 1
            node.keys[i+1] = key
            node.values[i+1] = value
        else:
            # Navigate internal node
            i = len(node.keys) - 1
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1
            
            if len(node.children[i].keys) == (2 * self.t) - 1:
                self._split_child(node, i)
                if key >= node.keys[i]:
                    i += 1
            self._insert_non_full(node.children[i], key, value)

    def _split_child(self, parent, index):
        t = self.t
        child = parent.children[index]
        new_node = BPlusNode(leaf=child.leaf)


        mid_idx = t - 1
        
        if child.leaf:
            # Leaf Split
            new_node.keys = child.keys[t:]
            new_node.values = child.values[t:]
            
            child.keys = child.keys[:t]
            child.values = child.values[:t]
            
            # LINKING LEAVES (Crucial B+ Feature)
            new_node.next = child.next
            child.next = new_node
            
            # Copy up the first key of the new node
            key_to_up = new_node.keys[0]
            
        else:
            # Internal Node Split
            new_node.keys = child.keys[t:]
            new_node.children = child.children[t:]
            
            key_to_up = child.keys[mid_idx]
            
            child.keys = child.keys[:mid_idx]
            child.children = child.children[:t]

        parent.children.insert(index + 1, new_node)
        parent.keys.insert(index, key_to_up)

    def range_search(self, start_key, end_key):
        """
        Optimized Range Search using Linked Leaves
        """
        results = []
        
        # 1. Find the starting leaf
        node = self.root
        while not node.leaf:
            i = 0
            while i < len(node.keys) and start_key >= node.keys[i]:
                i += 1
            node = node.children[i]
        
        # 2. Traverse the linked list (Horizontal Scan)
        while node:
            for i, key in enumerate(node.keys):
                if key >= start_key:
                    if key > end_key:
                        return results
                    results.append((key, node.values[i]))
            node = node.next  # Jump to next leaf directly
            
        return results

    def get_all_keys(self):
        # Traverse all leaves via linked list
        node = self.root
        while not node.leaf:
            node = node.children[0]
        
        keys = []
        while node:
            keys.extend(node.keys)
            node = node.next
        return keys

    def __contains__(self, key):
        return self.search(key) is not None
    
    def get(self, key, default=None):
        res = self.search(key)
        return res if res is not None else default
    
    def __len__(self):
        # Approximate size
        return len(self.get_all_keys())

# 2. Helper: Spell Checker
class SpellChecker:
    def __init__(self, vocab_list):
        self.vocab = vocab_list     

    def levenshtein(self, s1, s2):
        if len(s1) < len(s2): return self.levenshtein(s2, s1)
        if len(s2) == 0: return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

    def suggest(self, term):
        if term in self.vocab: return term
        best_word = None
        min_dist = float('inf')
        for word in self.vocab:
            if abs(len(word) - len(term)) > 2: continue
            dist = self.levenshtein(term, word)
            if dist < min_dist:
                min_dist = dist
                best_word = word
        return best_word if min_dist <= 2 else term

# 3. Main Engine: Ultimate IR System
class UltimateSearchEngine:
    def __init__(self, btree_degree=3):
        # B+ Tree 
        self.dictionary = BPlusTree(t=btree_degree)
        
        self.postings_lists = {}    
        self.documents = {}      
        self.doc_lengths = {}        
        self.next_doc_id = 1    
        self.total_docs = 0 
        self.avg_doc_len = 0
        self.stemmer = PorterStemmer() if NLP_AVAILABLE else None
        
        print(f" Engine Initialized with B+ Tree (t={btree_degree})")

    def read_file(self, file_path):
        try:
            if file_path.lower().endswith(".txt"):
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read()
            elif file_path.lower().endswith(".docx") and DOCX_AVAILABLE:
                doc = Document(file_path)
                return "\n".join(p.text for p in doc.paragraphs)
            return None
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return None

    def preprocess_text(self, text):
        text = re.sub(r"\d+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        
        if NLP_AVAILABLE:
            try:
                tokens = word_tokenize(text.lower())
            except:
                tokens = text.lower().split()
        else:
            tokens = text.lower().split()

        filtered_tokens = []
        for token in tokens:
            if token.isalpha() and len(token) > 1:
                if self.stemmer:
                    filtered_tokens.append(self.stemmer.stem(token))
                else:
                    filtered_tokens.append(token)
        return filtered_tokens

    def add_document(self, file_path):
        content = self.read_file(file_path)
        if content is None: return False
        
        doc_id = self.next_doc_id
        terms = self.preprocess_text(content)
        doc_len = len(terms)
        
        self.documents[doc_id] = {
            'name': os.path.basename(file_path),
            'path': file_path,
            'length': doc_len
        }
        self.doc_lengths[doc_id] = doc_len
        
        term_freqs = Counter(terms)
        term_positions = defaultdict(list)
        for pos, term in enumerate(terms):
            term_positions[term].append(pos + 1)
            
        for term, freq in term_freqs.items():
            posting = {
                'doc_id': doc_id,
                'freq': freq,
                'tf': freq / doc_len,
                'positions': term_positions[term]
            }
            
            if term not in self.dictionary:
                self.dictionary.insert(term, {
                    'doc_freq': 0, 
                    'total_freq': 0, 
                    'idf': 0.0
                })
                self.postings_lists[term] = []
            
            self.postings_lists[term].append(posting)
            
            stats = self.dictionary.get(term)
            stats['doc_freq'] = len(self.postings_lists[term])
            stats['total_freq'] += freq

        self.next_doc_id += 1
        return True

    def build_index(self, folder_path):
        if not os.path.exists(folder_path):
            print("Folder not found.")
            return False
            
        files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
                 if f.endswith(('.txt', '.docx'))]
        
        print(f"Building index for {len(files)} files...")
        count = 0
        for f in files:
            if self.add_document(f):
                count += 1
                print(f"  Indexed: {os.path.basename(f)}")
        
        self.total_docs = count
        if count > 0:
            self.avg_doc_len = sum(self.doc_lengths.values()) / count
            self._update_idf()
            
        return count > 0

    def _update_idf(self):
        # Probabilistic IDF calculation for BM25
        N = self.total_docs
        # B+ tree get_all_keys is efficient
        for key in self.dictionary.get_all_keys():
            stats = self.dictionary.get(key)
            df = stats['doc_freq']
            stats['idf'] = math.log((N - df + 0.5) / (df + 0.5) + 1)

    # SEARCH METHODS
    def search_bm25(self, query, k1=1.5, b=0.75):
        query_terms = self.preprocess_text(query)
        scores = defaultdict(float)
        
        # Spell Checking
        vocab = self.dictionary.get_all_keys()
        checker = SpellChecker(vocab)
        corrected_query = []
        for t in query_terms:
            sug = checker.suggest(t)
            corrected_query.append(sug)
            if sug != t:
                print(f"   (Auto-correction: '{t}' -> '{sug}')")
        
        for term in corrected_query:
            if term not in self.dictionary: continue
            
            stats = self.dictionary.get(term)
            idf = stats['idf']
            
            for p in self.postings_lists[term]:
                doc_id = p['doc_id']
                tf = p['freq']
                doc_len = self.doc_lengths[doc_id]
                
                # BM25 Formula
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_len / self.avg_doc_len))
                scores[doc_id] += idf * (numerator / denominator)
        
        return self._format_results(scores)

    def search_tfidf(self, query):
        query_terms = self.preprocess_text(query)
        scores = defaultdict(float)
        query_vec = Counter(query_terms)
        q_len = math.sqrt(sum(v**2 for v in query_vec.values()))
        
        for term, q_freq in query_vec.items():
            if term not in self.dictionary: continue
            q_weight = (q_freq / q_len) if q_len > 0 else 0
            stats = self.dictionary.get(term)
            idf = stats['idf']
            for p in self.postings_lists[term]:
                tfidf = p['tf'] * idf
                scores[p['doc_id']] += q_weight * tfidf
                
        for did in scores:
            scores[did] /= math.sqrt(self.doc_lengths[did]) if self.doc_lengths[did] > 0 else 1
        return self._format_results(scores)

    def search_boolean(self, query):
        terms = self.preprocess_text(query)
        if not terms: return []
        sets = []
        for t in terms:
            if t in self.postings_lists:
                sets.append({p['doc_id'] for p in self.postings_lists[t]})
            else:
                return [] 
        if not sets: return []
        result_ids = set.intersection(*sets)
        return [{'doc_id': did, 'name': self.documents[did]['name'], 'score': 1.0} 
                for did in result_ids]

    def search_rocchio(self, query, top_k=2):
        print(f"1. Initial Search for: '{query}'")
        initial_results = self.search_bm25(query)
        if not initial_results: return []

        relevant_text = []
        for res in initial_results[:top_k]:
            path = res['path']
            content = self.read_file(path)
            relevant_text.extend(self.preprocess_text(content))
        
        new_candidates = Counter(relevant_text).most_common(5)
        original_terms = self.preprocess_text(query)
        expanded_terms = list(original_terms)
        
        print("2. Expanding Query with:")
        for term, freq in new_candidates:
            if term not in original_terms:
                expanded_terms.append(term)
                print(f"   + {term} (from relevant docs)")
        
        new_query_str = " ".join(expanded_terms)
        print(f"3. Final Search for: '{new_query_str}'")
        return self.search_bm25(new_query_str)

    def _format_results(self, scores_dict):
        ranked = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)
        results = []
        for doc_id, score in ranked:
            doc = self.documents[doc_id]
            results.append({
                'doc_id': doc_id,
                'name': doc['name'],
                'path': doc['path'],
                'score': score
            })
        return results
    
    def range_search(self, start, end):
        return self.dictionary.range_search(start, end)
    
    def get_stats(self):
        print(f"Docs: {self.total_docs}, Terms: {len(self.dictionary)}")


# 4. Interface
def main():
    print("=== ULTIMATE IR SYSTEM (B+ Tree & BM25) ===\n")
    
    folder = "documents"
    if not os.path.exists(folder):
        os.makedirs(folder)
        with open(f"{folder}/d1.txt", "w") as f: f.write("Information retrieval using probabilistic models like BM25.")
        with open(f"{folder}/d2.txt", "w") as f: f.write("Search engines use boolean and vector space models.")
        with open(f"{folder}/d3.txt", "w") as f: f.write("Machine learning and neural networks in search.")
        print(" Created 'documents' folder with dummy files.")

    engine = UltimateSearchEngine()
    engine.build_index(folder)
    engine.get_stats()

    while True:
        print("\n" + "-"*40)
        print("1. Probabilistic Search (BM25) [Recommended]")
        print("2. Rocchio Search (Query Expansion)")
        print("3. Vector Search (TF-IDF)")
        print("4. Boolean Search (AND)")
        print("5. B+ Tree Range Search (Optimized)")
        print("6. Exit")
        
        choice = input("Select: ").strip()
        if choice == '6': break
        
        if choice == '5':
            s = input("Start term: ")
            e = input("End term: ")
            res = engine.range_search(s, e)
            print("Terms:", [k for k,v in res])
            continue

        q = input("Query: ").strip()
        if not q: continue
        
        results = []
        if choice == '1':
            
            results = engine.search_bm25(q)
        elif choice == '2':
            results = engine.search_rocchio(q)
        elif choice == '3':
            results = engine.search_tfidf(q)
        elif choice == '4':
            results = engine.search_boolean(q)
            
        print(f"\nResults ({len(results)} found):")
        for i, r in enumerate(results[:5], 1):
            print(f"{i}. {r['name']} (Score: {r['score']:.4f})")

if __name__ == "__main__":
    main()