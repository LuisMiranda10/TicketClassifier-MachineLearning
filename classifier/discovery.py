"""Descoberta de temas: TF-IDF → TruncatedSVD (LSA) → KMeans.

Ferramenta de **descoberta e interpretação**: os clusters ajudam a entender os dados e a definir a
taxonomia, mas não definem as filas de atendimento nem geram rótulos.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


@dataclass
class LsaSpace:
    """Representações do mesmo conjunto de textos: TF-IDF esparso e LSA denso normalizado."""

    vectorizer: TfidfVectorizer
    tfidf: spmatrix
    lsa: np.ndarray

    @property
    def terms(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()


def build_lsa_space(
    texts: list[str],
    stopwords: list[str],
    *,
    min_df: int,
    max_df: float,
    n_components: int,
    random_state: int,
) -> LsaSpace:
    """TF-IDF de palavras 1-2 (sem acentos, sem stopwords) e projeção LSA com norma unitária.

    Com vetores de norma 1, a distância euclidiana usada pelo KMeans equivale ao cosseno.
    """
    vectorizer = TfidfVectorizer(
        strip_accents="unicode",
        stop_words=stopwords,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(texts)
    n_components = min(n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    lsa = make_pipeline(
        TruncatedSVD(n_components=n_components, random_state=random_state), Normalizer(copy=False)
    ).fit_transform(tfidf)
    return LsaSpace(vectorizer=vectorizer, tfidf=tfidf, lsa=lsa)


def fit_kmeans(X: np.ndarray, k: int, random_state: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)


def sweep_k(X: np.ndarray, k_values: list[int], random_state: int) -> pd.DataFrame:
    """Para cada k: silhouette (cosseno; maior é melhor), inércia (cotovelo) e menor cluster."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(X, model.labels_, metric="cosine"),
                "inercia": model.inertia_,
                "menor_cluster": int(np.bincount(model.labels_).min()),
            }
        )
    return pd.DataFrame(rows)


def stability(X: np.ndarray, k: int, seeds: list[int]) -> float:
    """ARI médio entre partições obtidas com seeds diferentes (1 = sempre a mesma partição)."""
    labels = [fit_kmeans(X, k, seed) for seed in seeds]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))


def top_terms(
    tfidf: spmatrix, labels: np.ndarray, terms: np.ndarray, n: int
) -> dict[int, list[str]]:
    """Termos mais característicos de cada cluster.

    Score = peso médio do termo dentro do cluster − peso médio fora dele: privilegia o que
    distingue o cluster, não o que é comum a todos os tickets.
    """
    result = {}
    for cluster in np.unique(labels):
        inside = labels == cluster
        score = np.asarray(tfidf[inside].mean(axis=0)).ravel()
        score -= np.asarray(tfidf[~inside].mean(axis=0)).ravel()
        result[int(cluster)] = terms[np.argsort(-score)[:n]].tolist()
    return result


def cluster_summary(
    tfidf: spmatrix, labels: np.ndarray, terms: np.ndarray, n_terms: int
) -> pd.DataFrame:
    """Uma linha por cluster: tamanho, % do total e termos característicos."""
    keywords = top_terms(tfidf, labels, terms, n_terms)
    sizes = pd.Series(labels).value_counts()
    return (
        pd.DataFrame(
            {
                "cluster": list(keywords),
                "tickets": [int(sizes[c]) for c in keywords],
                "pct": [round(100 * sizes[c] / len(labels), 1) for c in keywords],
                "termos": [", ".join(words) for words in keywords.values()],
            }
        )
        .sort_values("tickets", ascending=False)
        .reset_index(drop=True)
    )
