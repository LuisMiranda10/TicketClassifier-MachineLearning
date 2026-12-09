import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from classifier.config import load_stopwords
from classifier.discovery import (
    build_lsa_space,
    cluster_summary,
    fit_kmeans,
    stability,
    sweep_k,
    top_terms,
)

TOPICS = {
    0: "impressora canon nao imprime papel atolado tinta",
    1: "cobrança duplicada fatura assinatura reembolso",
    2: "servidor aws fora do ar interrupção inatividade",
}


@pytest.fixture(scope="module")
def corpus():
    rng = np.random.default_rng(0)
    texts, truth = [], []
    for topic, words in TOPICS.items():
        vocab = words.split()
        for i in range(15):
            sample = rng.choice(vocab, size=5, replace=True).tolist()
            texts.append(f"Prezado suporte, {' '.join(sample)} detalhe{i}. Atenciosamente")
            truth.append(topic)
    return texts, np.array(truth)


@pytest.fixture(scope="module")
def space(corpus):
    texts, _ = corpus
    return build_lsa_space(
        texts, load_stopwords(), min_df=2, max_df=0.5, n_components=100, random_state=0
    )


def test_stopwords_and_accents_are_removed(space):
    terms = set(space.terms)
    assert "prezado" not in terms and "atenciosamente" not in terms
    assert "cobranca" in terms  # sem acento


def test_components_are_capped_and_rows_have_unit_norm(space, corpus):
    assert space.lsa.shape[0] == len(corpus[0])
    assert space.lsa.shape[1] < 100
    np.testing.assert_allclose(np.linalg.norm(space.lsa, axis=1), 1.0, atol=1e-6)


def test_kmeans_recovers_well_separated_topics(space, corpus):
    labels = fit_kmeans(space.lsa, k=3, random_state=0)
    assert adjusted_rand_score(corpus[1], labels) > 0.9
    assert stability(space.lsa, k=3, seeds=[0, 1, 2]) > 0.9


def test_top_terms_are_distinctive_per_cluster(space, corpus):
    terms = top_terms(space.tfidf, corpus[1], space.terms, n=3)
    assert any(t in terms[0] for t in ("impressora", "canon", "tinta", "papel", "atolado"))
    assert any(t in terms[1] for t in ("cobranca", "fatura", "reembolso", "assinatura"))


def test_sweep_and_summary_shapes(space, corpus):
    sweep = sweep_k(space.lsa, [2, 3, 4], random_state=0)
    assert sweep["k"].tolist() == [2, 3, 4]
    assert sweep.loc[sweep["silhouette"].idxmax(), "k"] == 3
    summary = cluster_summary(space.tfidf, corpus[1], space.terms, n_terms=3)
    assert summary["tickets"].sum() == len(corpus[0])
