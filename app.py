import io
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Аналіз центральності вузлів",
    page_icon="📊",
    layout="wide",
)


REQUIRED_NODE_COLUMNS = {"node_id", "node_name", "node_type", "criticality"}
REQUIRED_LINK_COLUMNS = {"link_id", "source_node", "target_node"}


DEMO_NODES = pd.DataFrame(
    [
        {"node_id": "FW1", "node_name": "Firewall", "node_type": "security", "ip_address": "192.168.0.1", "segment": "Perimeter", "criticality": "high"},
        {"node_id": "R1", "node_name": "Router", "node_type": "router", "ip_address": "192.168.1.1", "segment": "Core", "criticality": "high"},
        {"node_id": "SW1", "node_name": "Main Switch", "node_type": "switch", "ip_address": "192.168.1.2", "segment": "Core", "criticality": "high"},
        {"node_id": "SRV1", "node_name": "Application Server", "node_type": "server", "ip_address": "192.168.1.10", "segment": "Servers", "criticality": "medium"},
        {"node_id": "DB1", "node_name": "Database", "node_type": "database", "ip_address": "192.168.1.20", "segment": "Servers", "criticality": "high"},
        {"node_id": "PC1", "node_name": "Workstation", "node_type": "pc", "ip_address": "192.168.1.101", "segment": "Users", "criticality": "low"},
        {"node_id": "AP1", "node_name": "Access Point", "node_type": "wireless", "ip_address": "192.168.1.30", "segment": "Users", "criticality": "medium"},
    ]
)


DEMO_LINKS = pd.DataFrame(
    [
        {"link_id": "L1", "source_node": "FW1", "target_node": "R1", "link_type": "network"},
        {"link_id": "L2", "source_node": "R1", "target_node": "SW1", "link_type": "network"},
        {"link_id": "L3", "source_node": "SW1", "target_node": "SRV1", "link_type": "network"},
        {"link_id": "L4", "source_node": "SW1", "target_node": "DB1", "link_type": "database"},
        {"link_id": "L5", "source_node": "SW1", "target_node": "PC1", "link_type": "access"},
        {"link_id": "L6", "source_node": "SW1", "target_node": "AP1", "link_type": "wireless"},
        {"link_id": "L7", "source_node": "SRV1", "target_node": "DB1", "link_type": "database"},
        {"link_id": "L8", "source_node": "AP1", "target_node": "PC1", "link_type": "wireless"},
    ]
)


@st.cache_data
def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file).fillna("")


def normalize_identifiers(nodes_df: pd.DataFrame, links_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    nodes_df = nodes_df.copy()
    links_df = links_df.copy()
    nodes_df["node_id"] = nodes_df["node_id"].astype(str).str.strip()
    links_df["source_node"] = links_df["source_node"].astype(str).str.strip()
    links_df["target_node"] = links_df["target_node"].astype(str).str.strip()
    return nodes_df, links_df


def validate_data(nodes_df: pd.DataFrame, links_df: pd.DataFrame) -> Tuple[bool, list[str]]:
    messages: list[str] = []

    missing_nodes = REQUIRED_NODE_COLUMNS - set(nodes_df.columns)
    missing_links = REQUIRED_LINK_COLUMNS - set(links_df.columns)

    if missing_nodes:
        messages.append(f"У таблиці вузлів відсутні стовпці: {', '.join(sorted(missing_nodes))}")
    if missing_links:
        messages.append(f"У таблиці зв'язків відсутні стовпці: {', '.join(sorted(missing_links))}")

    if messages:
        return False, messages

    nodes_df, links_df = normalize_identifiers(nodes_df, links_df)
    node_ids = set(nodes_df["node_id"])
    source_ids = set(links_df["source_node"])
    target_ids = set(links_df["target_node"])
    unknown_ids = sorted((source_ids | target_ids) - node_ids)

    if nodes_df["node_id"].duplicated().any():
        duplicates = sorted(nodes_df.loc[nodes_df["node_id"].duplicated(), "node_id"].unique())
        messages.append(f"Знайдено дублікати node_id: {', '.join(duplicates)}")

    if unknown_ids:
        messages.append(f"У таблиці зв'язків є вузли, яких немає в таблиці вузлів: {', '.join(unknown_ids)}")

    return len(messages) == 0, messages


def build_graph(nodes_df: pd.DataFrame, links_df: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()

    for _, row in nodes_df.iterrows():
        attributes: Dict[str, str] = row.to_dict()
        node_id = str(attributes.pop("node_id")).strip()
        graph.add_node(node_id, **attributes)

    for _, row in links_df.iterrows():
        attributes = row.to_dict()
        source = str(attributes.pop("source_node")).strip()
        target = str(attributes.pop("target_node")).strip()
        graph.add_edge(source, target, **attributes)

    return graph


def calculate_centrality(graph: nx.Graph, nodes_df: pd.DataFrame) -> pd.DataFrame:
    if graph.number_of_nodes() == 0:
        return pd.DataFrame()

    degree = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(graph, normalized=True)
    closeness = nx.closeness_centrality(graph)

    try:
        eigenvector = nx.eigenvector_centrality(graph, max_iter=1000, tol=1e-06)
    except (nx.PowerIterationFailedConvergence, nx.NetworkXException):
        eigenvector = {node: 0.0 for node in graph.nodes()}

    result = pd.DataFrame(
        {
            "node_id": list(graph.nodes()),
            "degree": [degree[node] for node in graph.nodes()],
            "betweenness": [betweenness[node] for node in graph.nodes()],
            "closeness": [closeness[node] for node in graph.nodes()],
            "eigenvector": [eigenvector[node] for node in graph.nodes()],
        }
    )

    result["average_score"] = result[["degree", "betweenness", "closeness", "eigenvector"]].mean(axis=1)
    result = result.merge(
        nodes_df[[col for col in ["node_id", "node_name", "node_type", "criticality"] if col in nodes_df.columns]],
        on="node_id",
        how="left",
    )
    result = result.sort_values("average_score", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result) + 1))
    return result


def draw_network_graph(graph: nx.Graph, centrality_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 7))
    position = nx.spring_layout(graph, seed=42, k=0.8)

    scores = centrality_df.set_index("node_id")["average_score"].to_dict()
    node_sizes = [900 + scores.get(node, 0) * 3500 for node in graph.nodes()]

    labels = {}
    for node, data in graph.nodes(data=True):
        name = data.get("node_name", node)
        labels[node] = f"{node}\n{name}"

    nx.draw_networkx_edges(graph, position, ax=ax, width=1.8, alpha=0.5)
    nx.draw_networkx_nodes(graph, position, ax=ax, node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_labels(graph, position, labels=labels, ax=ax, font_size=9)

    ax.set_title("Граф мережевої інфраструктури")
    ax.axis("off")
    fig.tight_layout()
    return fig


def render_summary(centrality_df: pd.DataFrame, graph: nx.Graph) -> None:
    leader = centrality_df.iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Вузлів", graph.number_of_nodes())
    col2.metric("Зв'язків", graph.number_of_edges())
    col3.metric("Лідер", str(leader["node_id"]))
    col4.metric("Середній бал", f"{leader['average_score']:.3f}")

    st.success(
        f"Найбільш центральний вузол — {leader['node_id']} ({leader.get('node_name', '')}). "
        "Він має найвище середнє значення за обраними показниками центральності."
    )


def main() -> None:
    st.title("Інтерактивна система аналізу центральності вузлів")
    st.write(
        "Застосунок завантажує CSV-таблиці вузлів і зв'язків, будує граф мережі "
        "та розраховує degree, betweenness, closeness і eigenvector centrality."
    )

    with st.sidebar:
        st.header("Вхідні дані")
        use_demo = st.checkbox("Використати демонстраційні дані", value=True)
        nodes_file = st.file_uploader("CSV з вузлами", type=["csv"])
        links_file = st.file_uploader("CSV зі зв'язками", type=["csv"])

        st.divider()
        st.caption("Шаблони CSV для перевірки структури")
        st.download_button(
            "Завантажити nodes.csv",
            data=dataframe_to_csv_bytes(DEMO_NODES),
            file_name="nodes.csv",
            mime="text/csv",
        )
        st.download_button(
            "Завантажити links.csv",
            data=dataframe_to_csv_bytes(DEMO_LINKS),
            file_name="links.csv",
            mime="text/csv",
        )

    if use_demo or not (nodes_file and links_file):
        nodes_df = DEMO_NODES.copy()
        links_df = DEMO_LINKS.copy()
        st.info("Показано демонстраційні дані. Щоб проаналізувати свою мережу, вимкніть демо-режим і завантажте два CSV-файли.")
    else:
        try:
            nodes_df = read_uploaded_csv(nodes_file)
            links_df = read_uploaded_csv(links_file)
        except Exception as exc:
            st.error(f"Не вдалося прочитати CSV-файли: {exc}")
            st.stop()

    tab_data, tab_results, tab_graph = st.tabs(["Вхідні таблиці", "Результати", "Граф мережі"])

    with tab_data:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Таблиця вузлів")
            st.dataframe(nodes_df, use_container_width=True)
        with col2:
            st.subheader("Таблиця зв'язків")
            st.dataframe(links_df, use_container_width=True)

    ok, validation_messages = validate_data(nodes_df, links_df)
    if not ok:
        for message in validation_messages:
            st.error(message)
        st.stop()

    nodes_df, links_df = normalize_identifiers(nodes_df, links_df)
    graph = build_graph(nodes_df, links_df)
    centrality_df = calculate_centrality(graph, nodes_df)

    with tab_results:
        st.subheader("Підсумкові показники")
        render_summary(centrality_df, graph)

        st.subheader("Рейтинг вузлів")
        st.dataframe(
            centrality_df.style.format(
                {
                    "degree": "{:.3f}",
                    "betweenness": "{:.3f}",
                    "closeness": "{:.3f}",
                    "eigenvector": "{:.3f}",
                    "average_score": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

        st.download_button(
            "Завантажити результати CSV",
            data=dataframe_to_csv_bytes(centrality_df),
            file_name="centrality_results.csv",
            mime="text/csv",
        )

        st.subheader("Порівняння показників центральності")
        chart_df = centrality_df.set_index("node_id")[["degree", "betweenness", "closeness", "eigenvector"]]
        st.bar_chart(chart_df)

    with tab_graph:
        st.subheader("Візуалізація мережі")
        fig = draw_network_graph(graph, centrality_df)
        st.pyplot(fig, clear_figure=True)

        with st.expander("Список ребер графа"):
            st.dataframe(nx.to_pandas_edgelist(graph), use_container_width=True)


if __name__ == "__main__":
    main()
