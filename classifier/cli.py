"""Linha de comando do projeto: `uv run ticket-classifier <comando>`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from classifier.annotation import (
    AnnotationSession,
    ReviewSession,
    label_options,
    read_reviews,
    sample_stage_a,
)
from classifier.config import (
    DEV_CLUSTERS_CSV,
    DEV_LABELS_CSV,
    LABELS_DIR,
    MODEL_PATH,
    PACKAGE_DIR,
    RAW_CSV,
    REPORTS_DIR,
    SPLITS_CSV,
    dev_review_csv,
    dev_sample_csv,
    load_params,
    load_stopwords,
    load_taxonomy,
)
from classifier.dataset import (
    DEV,
    TEST,
    assert_no_test_leakage,
    dev_tickets,
    load_labels,
    load_split,
    load_tickets,
    make_split,
    save_split,
    ticket_texts,
)
from classifier.discovery import (
    build_lsa_space,
    cluster_summary,
    fit_kmeans,
    stability,
    sweep_k,
)
from classifier.rules import PriorityRules, QueueRules


def cmd_split(args: argparse.Namespace) -> None:
    """Gera data/splits.csv (dev/teste) de forma determinística."""
    params = load_params()
    df = load_tickets()
    splits = make_split(
        df,
        test_size=params["split"]["test_size"],
        threshold=params["split"]["near_duplicate_threshold"],
        random_state=params["random_state"],
    )
    save_split(splits, SPLITS_CSV)
    counts = splits["split"].value_counts()
    multi = splits.groupby("dup_group").size().pipe(lambda s: s[s > 1])
    print(
        f"{SPLITS_CSV.name}: dev={counts.get(DEV, 0)} teste={counts.get(TEST, 0)} "
        f"| grupos de quase-duplicatas com 2+ tickets: {len(multi)} ({int(multi.sum())} tickets)"
    )


def cmd_discover(args: argparse.Namespace) -> None:
    """Descoberta de temas no dev: varredura de k, clusters do k escolhido e seus termos."""
    params = load_params()
    cfg, seed = params["discovery"], params["random_state"]
    dev = dev_tickets(load_tickets(), load_split())
    space = build_lsa_space(
        ticket_texts(dev),
        load_stopwords(),
        min_df=cfg["tfidf_min_df"],
        max_df=cfg["tfidf_max_df"],
        n_components=cfg["svd_components"],
        random_state=seed,
    )
    sweep = sweep_k(space.lsa, cfg["k_values"], seed)
    sweep["estabilidade_ari"] = [
        stability(space.lsa, k, cfg["stability_seeds"]) for k in sweep["k"]
    ]

    labels = fit_kmeans(space.lsa, cfg["chosen_k"], seed)
    summary = cluster_summary(space.tfidf, labels, space.terms, cfg["n_top_terms"])
    DEV_CLUSTERS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticket_id": dev["ticket_id"], "cluster": labels}).to_csv(
        DEV_CLUSTERS_CSV, index=False
    )
    print(sweep.round(3).to_string(index=False))
    print(f"\nk={cfg['chosen_k']}:")
    print(summary.to_string(index=False))


def cmd_rules(args: argparse.Namespace) -> None:
    """Aplica as regras de fila e prioridade no dev: cobertura e distribuição previstas.

    Só imprime o resumo: as predições por ticket nunca são mostradas na anotação, para não
    ancorar quem rotula.
    """
    taxonomy = load_taxonomy()
    dev = dev_tickets(load_tickets(), load_split())
    predicted = pd.concat(
        [
            dev[["ticket_id"]],
            QueueRules(taxonomy).predict(dev),
            PriorityRules(taxonomy).predict(dev),
        ],
        axis=1,
    )

    queue = predicted["rules_queue"].fillna("(abstenção)")
    table = pd.crosstab(queue, predicted["priority"], margins=True, margins_name="total")
    table = table.reindex(columns=["alta", "media", "baixa", "total"], fill_value=0)

    abstention = predicted["rules_queue"].isna().mean()
    urgency = predicted["declared_urgency"].mean()
    print(f"dev: {len(predicted)} tickets | abstenção das regras: {abstention:.1%}")
    print(f"urgência declarada: {urgency:.1%} dos tickets (não eleva a prioridade)")
    print(table.to_string())
    if DEV_CLUSTERS_CSV.exists():
        clusters = pd.read_csv(DEV_CLUSTERS_CSV).set_index("ticket_id")["cluster"]
        print("\nfila das regras × cluster da descoberta:")
        by_cluster = pd.crosstab(
            pd.Series(clusters.loc[predicted["ticket_id"]].to_numpy(), name="cluster"),
            pd.Series(queue.to_numpy(), name="fila"),
        )
        print(by_cluster.to_string())


def cmd_sample(args: argparse.Namespace) -> None:
    """Amostra da etapa A (dev): estratificada por cluster, um ticket por quase-duplicata."""
    params = load_params()
    path = dev_sample_csv("A")
    if path.exists() and not args.force:
        raise SystemExit(f"{path.name} já existe (é determinística); use --force para refazer")
    if not DEV_CLUSTERS_CSV.exists():
        raise SystemExit("clusters do dev não encontrados: rode `make discover` antes")
    splits = load_split()
    dev = dev_tickets(load_tickets(), splits)
    clusters = pd.read_csv(DEV_CLUSTERS_CSV)
    sample = sample_stage_a(
        dev, clusters, params["annotation"]["stage_a_size"], params["random_state"]
    )
    assert_no_test_leakage(sample["ticket_id"], splits)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)

    share = pd.DataFrame(
        {
            "dev_pct": clusters["cluster"].value_counts(normalize=True),
            "amostra": sample["cluster"].value_counts(),
            "amostra_pct": sample["cluster"].value_counts(normalize=True),
        }
    ).sort_index()
    print(f"{path.name}: {len(sample)} tickets do dev (de {len(dev)})")
    print((share * [100, 1, 100]).round(1).to_string())


def cmd_annotate(args: argparse.Namespace) -> None:
    """Sessão interativa de anotação de um lote do dev (salva a cada resposta)."""
    path = dev_sample_csv(args.batch)
    if not path.exists():
        raise SystemExit(f"{path.name} não existe: rode `make sample` antes")
    sample = pd.read_csv(path).sort_values("order")
    assert_no_test_leakage(sample["ticket_id"], load_split())
    tickets = load_tickets().set_index("ticket_id").loc[sample["ticket_id"]].reset_index()
    session = AnnotationSession(tickets, DEV_LABELS_CSV, batch=args.batch, taxonomy=load_taxonomy())
    session.run()


def cmd_review(args: argparse.Namespace) -> None:
    """Revisão dos rótulos de um lote do dev com o codebook atual (Enter mantém)."""
    path = dev_sample_csv(args.batch)
    if not path.exists() or not DEV_LABELS_CSV.exists():
        raise SystemExit(f"nada a revisar no lote {args.batch}: rode `make annotate` antes")
    sample = pd.read_csv(path).sort_values("order")
    assert_no_test_leakage(sample["ticket_id"], load_split())
    tickets = load_tickets().set_index("ticket_id").loc[sample["ticket_id"]].reset_index()
    session = ReviewSession(
        tickets,
        DEV_LABELS_CSV,
        dev_review_csv(args.batch),
        batch=args.batch,
        taxonomy=load_taxonomy(),
    )
    session.run()


def cmd_labels(args: argparse.Namespace) -> None:
    """Progresso da anotação do dev e contagem por rótulo (com a regra de fusão)."""
    if not DEV_LABELS_CSV.exists():
        raise SystemExit("nenhum rótulo do dev ainda: rode `make annotate`")
    taxonomy = load_taxonomy()
    options = label_options(taxonomy)
    labels = load_labels(DEV_LABELS_CSV, allowed=options.values(), splits=load_split(), split=DEV)
    for sample_path in sorted(LABELS_DIR.glob("dev_sample_*.csv")):
        ids = set(pd.read_csv(sample_path)["ticket_id"])
        done = labels["ticket_id"].isin(ids).sum()
        print(f"{sample_path.name}: {done}/{len(ids)} rotulados")

    min_n = load_params()["annotation"]["min_examples_per_queue"]
    order = list(options.values())
    table = pd.DataFrame(
        {
            "rotulos": labels["label"].value_counts().reindex(order, fill_value=0),
            "duvidas": labels.groupby("label")["doubt"].sum().reindex(order, fill_value=0),
        }
    )
    table["pct"] = (100 * table["rotulos"] / max(len(labels), 1)).round(1)
    queues = order[:-1]  # a última opção é fora_escopo
    table["alerta"] = [
        f"< {min_n}: fundir ou triagem" if q in queues and n < min_n else ""
        for q, n in zip(table.index, table["rotulos"], strict=True)
    ]
    print(f"\n{len(labels)} rótulos no dev:\n{table.to_string()}")

    for review_path in sorted(LABELS_DIR.glob("dev_review_*.csv")):
        reviews = read_reviews(review_path)
        changed = reviews[reviews["changed"]]
        print(
            f"\n{review_path.name}: {len(reviews)} revisados, {len(changed)} mudaram "
            f"({len(changed) / max(len(reviews), 1):.0%})"
        )
        if not changed.empty:
            moves = changed.groupby(["label_before", "label_after"]).size()
            print(moves.rename("tickets").to_string())

    notes = labels[labels["doubt"] | labels["note"].ne("")]
    if not notes.empty:
        print("\ndúvidas e notas (insumo para revisar o codebook):")
        for row in notes.itertuples():
            flag = "?" if row.doubt else " "
            print(f"  {flag} {row.ticket_id:>5} {row.label:<18} {row.note}")


def cmd_train(args: argparse.Namespace) -> None:
    """Seleção de modelo no dev, τ e treino final (modelo + reports/dev_metrics.json)."""
    from classifier.train import train

    summary = train(batches=args.batches)
    print(
        f"treino: {summary['treino']['tickets']} tickets do dev | {summary['treino']['por_fila']}"
    )
    print("\nvalidação cruzada no dev (macro-F1, média ± desvio entre dobras):")
    for row in summary["comparacao"]:
        print(f"  {row['modelo']:<26} {row['f1_macro_media']:.3f} ± {row['f1_macro_desvio']:.3f}")
    hp = summary["hiperparametros"]
    print(
        f"\nescolhido: {summary['modelo']} "
        f"(C={hp['C']}, n-gramas de caracteres={hp['char_ngrams']})"
    )
    oof, tau = summary["out_of_fold"], summary["limiar"]
    print(f"out-of-fold: macro-F1 {oof['f1_macro']:.3f} | acurácia {oof['acuracia']:.3f}")
    print(
        f"τ = {tau['tau']:.3f}: {tau['cobertura']:.0%} roteados automaticamente com "
        f"{tau['acuracia']:.0%} de acerto (meta {tau['acuracia_alvo']:.0%}); "
        "o resto vai para triagem"
    )
    print(f"\nmodelo salvo em {MODEL_PATH.relative_to(PACKAGE_DIR.parent)}")
    print(
        f"relatório do dev em {(REPORTS_DIR / 'dev_metrics.json').relative_to(PACKAGE_DIR.parent)}"
    )


def cmd_predict(args: argparse.Namespace) -> None:
    """Classifica os tickets de um CSV (padrão: o dataset inteiro) e grava as predições."""
    from classifier.predict import TicketClassifier, predictions_table

    classifier = TicketClassifier.load()
    df = load_tickets(args.input)
    table = predictions_table(df, classifier.predict_frame(df))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    triage = table["rota"].eq("triagem")
    print(f"{len(table)} tickets classificados → {output}")
    print(
        f"modelo {classifier.model_id} | taxonomia v{classifier.taxonomy_version} "
        f"| τ = {classifier.tau:.3f}"
    )
    print(f"rota: {(~triage).mean():.0%} direto para a fila, {triage.mean():.0%} para triagem")
    reasons = table.loc[triage, "motivos_triagem"].str.split("; ").explode().value_counts()
    print("motivos de triagem:", ", ".join(f"{k} {v}" for k, v in reasons.items()))
    by_queue = pd.crosstab(table["fila"], table["rota"], margins=True, margins_name="total")
    print(f"\nfila prevista × rota:\n{by_queue.to_string()}")
    print(f"\nprioridade:\n{table['prioridade'].value_counts().to_string()}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Avaliação única no teste: baselines × modelos, IC por bootstrap e roteamento com τ."""
    from classifier.holdout import evaluate_holdout

    s = evaluate_holdout(force=args.force)
    t, b = s["teste"], s["bootstrap"]
    print(
        f"teste: {t['tickets_com_fila']} tickets com fila (+{t['fora_escopo']} fora de escopo), "
        f"{t['rotulos_em_duvida']} rótulos em dúvida | modelo {s['modelo_id']} | "
        f"rótulos {s['rotulos_id']}"
    )
    print(
        f"\nmétricas no teste (IC de {b['confianca']:.0%}, bootstrap de {b['amostras']} "
        f"reamostragens de {b['grupos']} grupos de quase-duplicatas):"
    )
    print(f"  {'modelo':<31} {'macro-F1':<20} {'acurácia':<20} {'κ':<20} Δ macro-F1 vs regras")

    def fmt(row: dict, key: str) -> str:
        if row[key] is None:
            return "—"
        sign = "+" if key == "dif_f1_macro" else ""  # diferença com sinal
        low, high = row[f"{key}_inf"], row[f"{key}_sup"]
        return f"{row[key]:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"

    for row in s["comparacao"]:
        flag = " (oficial)" if row["modelo"] == s["modelo_oficial"] else ""
        print(
            f"  {row['modelo'] + flag:<31} {fmt(row, 'f1_macro'):<20} {fmt(row, 'acuracia'):<20} "
            f"{fmt(row, 'kappa'):<20} {fmt(row, 'dif_f1_macro')}"
        )
    print(f"\nF1 por fila ({s['modelo_oficial']}):")
    for fila, row in s["por_fila"].items():
        print(
            f"  {fila:<18} F1 {row['f1']:.2f} [{row['f1_inf']:.2f}, {row['f1_sup']:.2f}] "
            f"| precisão {row['precisao']:.2f} | recall {row['recall']:.2f} | n={row['suporte']}"
        )
    r, dev = s["roteamento"], s["roteamento"]["esperado_no_dev"]
    print(
        f"\nroteamento (τ = {dev['tau']:.3f} + sinalizações): {r['cobertura']:.0%} direto para a "
        f"fila com {r['acuracia_roteados']:.0%} de acerto "
        f"(no dev: {dev['cobertura']:.0%} e {dev['acuracia']:.0%})"
    )
    print(
        f"  triagem: {r['tickets'] - r['roteados']} tickets {r['motivos_triagem']}; "
        f"a fila sugerida acerta {r['acuracia_sugestao_na_triagem']:.0%} deles"
    )
    for item in r["fora_escopo"]:
        print(
            f"  fora de escopo {item['ticket_id']}: rota {item['rota']} {item['motivos_triagem']}"
        )
    print("\nsem os rótulos em dúvida (macro-F1):")
    for name, m in s["sem_rotulos_em_duvida"].items():
        print(f"  {name:<31} {m['f1_macro']:.3f}")
    print(
        "\nrelatório em classifier/reports/test_metrics.json | "
        "figuras em classifier/reports/figures/modelo_*_teste.png"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ticket-classifier", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("split", help="divide os tickets em dev/teste (data/splits.csv)").set_defaults(
        func=cmd_split
    )
    sub.add_parser(
        "discover", help="descoberta de temas no dev (TF-IDF → SVD → KMeans)"
    ).set_defaults(func=cmd_discover)
    sub.add_parser(
        "rules", help="aplica as regras de fila e prioridade no dev (cobertura e distribuição)"
    ).set_defaults(func=cmd_rules)
    sample = sub.add_parser("sample", help="amostra da etapa A do dev para rotulação")
    sample.add_argument("--force", action="store_true", help="refaz a amostra se já existir")
    sample.set_defaults(func=cmd_sample)
    annotate = sub.add_parser("annotate", help="sessão interativa de anotação de um lote do dev")
    annotate.add_argument("--batch", default="A", help="lote a rotular (padrão: A)")
    annotate.set_defaults(func=cmd_annotate)
    review = sub.add_parser("review", help="revisa os rótulos de um lote com o codebook atual")
    review.add_argument("--batch", default="A", help="lote a revisar (padrão: A)")
    review.set_defaults(func=cmd_review)
    train = sub.add_parser("train", help="seleção de modelo no dev, τ e treino final")
    train.add_argument(
        "--batches", nargs="*", default=None, help="lotes de rótulos a usar (padrão: todos)"
    )
    train.set_defaults(func=cmd_train)
    predict = sub.add_parser(
        "predict", help="classifica os tickets de um CSV com o modelo treinado"
    )
    predict.add_argument("--input", default=str(RAW_CSV), help="CSV com ticket_id, subject, body")
    predict.add_argument(
        "--output", default=str(REPORTS_DIR / "predictions.csv"), help="CSV de saída"
    )
    predict.set_defaults(func=cmd_predict)
    evaluate = sub.add_parser(
        "evaluate", help="avaliação única no teste (baselines × modelos, IC, roteamento)"
    )
    evaluate.add_argument(
        "--force",
        action="store_true",
        help="reavalia mesmo se o teste já avaliou outro modelo ou outros rótulos",
    )
    evaluate.set_defaults(func=cmd_evaluate)
    sub.add_parser("labels", help="progresso e contagem dos rótulos do dev").set_defaults(
        func=cmd_labels
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
