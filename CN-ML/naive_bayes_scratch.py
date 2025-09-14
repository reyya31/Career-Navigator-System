import numpy as np
import re
import math
from collections import Counter
from typing import List, Dict, Any

class NaiveBayesScratch:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha  # Laplace smoothing parameter
        self.classes = []    # Unique class labels
        self.vocab = {}      # Vocabulary mapping
        self.class_priors = {}  # P(class)
        self.word_likelihoods = {}  # P(word|class)
        self.vocab_size = 0
    
    def fit(self, X: List[List[str]], y: List[str]) -> None:
        self.classes = sorted(set(y))
        self._build_vocabulary(X)
        
        # Calculating class priors P(class)
        self._calculate_priors(y)
        
        # Calculating word likelihoods P(word|class)
        self._calculate_likelihoods(X, y)
    
    def _build_vocabulary(self, X: List[List[str]]) -> None:
        vocab_set = set()
        for document in X:
            vocab_set.update(document)
        
        self.vocab = {word: idx for idx, word in enumerate(sorted(vocab_set))}
        self.vocab_size = len(self.vocab)
    
    def _calculate_priors(self, y: List[str]) -> None:
        total_docs = len(y)
        class_counts = Counter(y)
        
        for class_label in self.classes:
            self.class_priors[class_label] = class_counts[class_label] / total_docs
    
    def _calculate_likelihoods(self, X: List[List[str]], y: List[str]) -> None:
        word_counts = {class_label: np.zeros(self.vocab_size) for class_label in self.classes}
        total_words_per_class = {class_label: 0 for class_label in self.classes}
        for document, class_label in zip(X, y):
            for word in document:
                if word in self.vocab:
                    word_idx = self.vocab[word]
                    word_counts[class_label][word_idx] += 1
                    total_words_per_class[class_label] += 1
        
        # Calculating probabilities with Laplace smoothing
        self.word_likelihoods = {}
        for class_label in self.classes:
            denominator = total_words_per_class[class_label] + self.alpha * self.vocab_size
            self.word_likelihoods[class_label] = [
                (word_counts[class_label][idx] + self.alpha) / denominator
                for idx in range(self.vocab_size)
            ]
    
    def predict(self, X: List[List[str]]) -> List[str]:
        return [self._predict_single(document) for document in X]
    
    def _predict_single(self, document: List[str]) -> str:
        best_class = None
        best_score = -float('inf')
        
        for class_label in self.classes:
            score = math.log(self.class_priors[class_label])
            for word in document:
                if word in self.vocab:
                    word_idx = self.vocab[word]
                    likelihood = self.word_likelihoods[class_label][word_idx]
                    score += math.log(likelihood)
                else:
                    score += math.log(1e-10)
            if score > best_score:
                best_score = score
                best_class = class_label
        
        return best_class
    
    def predict_proba(self, document: List[str]) -> Dict[str, float]:
        scores = {}
        total = 0.0
        
        for class_label in self.classes:
            score = self.class_priors[class_label]
    
            for word in document:
                if word in self.vocab:
                    word_idx = self.vocab[word]
                    score *= self.word_likelihoods[class_label][word_idx]
                else:
                    score *= 1e-10
            
            scores[class_label] = score
            total += score
    
        if total > 0:
            for class_label in scores:
                scores[class_label] /= total
        
        return scores

# Text preprocessing functions
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)  # Removing non-alphabet characters
    text = re.sub(r'\s+', ' ', text).strip()  # Removing extra spaces
    return text



def tokenize(text: str) -> List[str]:
    text = preprocess_text(text)
    return [word for word in text.split() if len(word) > 2]  # Removing short words

def load_and_preprocess_data(file_path: str):
    import pandas as pd
    
    df = pd.read_csv(file_path)
    
    def reduce_career(career):
        career = str(career).lower()
        if 'web' in career and 'developer' in career: return 'Web Developer'
        elif 'data' in career and 'analyst' in career: return 'Data Analyst'
        elif 'project' in career and 'manager' in career: return 'Project Manager'
        elif 'ui' in career or 'ux' in career: return 'UI/UX Designer'
        elif 'ai' in career or 'ml' in career: return 'AI/ML Engineer'
        else: return 'Software Developer'
    
    df['target'] = df['recommended_career'].apply(reduce_career)
    
    # Merge features and tokenize
    df['combined_text'] = df['subjects'] + ' ' + df['skills'] + ' ' + df['interest']
    X_tokens = [tokenize(text) for text in df['combined_text']]
    y = df['target'].tolist()
    
    return X_tokens, y, df

if __name__ == "__main__":
    print("Naive Bayes from Scratch Implementation")
    print("Usage: from naive_bayes_scratch import NaiveBayesScratch, load_and_preprocess_data")