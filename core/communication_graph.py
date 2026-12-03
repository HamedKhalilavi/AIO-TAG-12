from collections import Counter

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


class CommunicationGraphEngine:
    """Count observed sender-to-recipient links and visualize the busiest contacts."""

    def __init__(self):
        self.G = nx.DiGraph()
        self.undirected_G = nx.Graph()
        self.top_communicators = []
        self.top_pairs = []
        self.total_people = 0
        self.total_links = 0

    def build_graph(self, df: pd.DataFrame, max_nodes: int = 45) -> nx.DiGraph:
        activity = Counter()
        edges = Counter()
        pairs = Counter()
        for sender, recipients in df[["from", "to"]].itertuples(index=False, name=None):
            activity[sender] += 1
            for recipient in recipients.split(", "):
                if not recipient or recipient == sender:
                    continue
                activity[recipient] += 1
                edges[sender, recipient] += 1
                pairs[tuple(sorted((sender, recipient)))] += 1

        ranked_people = sorted(activity.items(), key=lambda item: (-item[1], item[0]))
        ranked_pairs = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))
        self.total_people = len(activity)
        self.total_links = len(edges)
        self.top_communicators = [
            {"Address": address, "Messages": count} for address, count in ranked_people[:20]
        ]
        self.top_pairs = [
            {"Contact A": first, "Contact B": second, "Messages": count}
            for (first, second), count in ranked_pairs[:20]
        ]

        selected = dict(ranked_people[:max_nodes])
        self.G = nx.DiGraph()
        self.undirected_G = nx.Graph()
        for graph in (self.G, self.undirected_G):
            graph.add_nodes_from((address, {"messages": count}) for address, count in selected.items())
        self.G.add_weighted_edges_from(
            (u, v, count) for (u, v), count in edges.items() if u in selected and v in selected
        )
        self.undirected_G.add_weighted_edges_from(
            (u, v, count) for (u, v), count in pairs.items() if u in selected and v in selected
        )
        return self.G

    def create_plotly_figure(self, height: int = 490) -> go.Figure:
        graph = self.undirected_G
        positions = nx.spring_layout(graph, seed=42)
        edge_x, edge_y = [], []
        for u, v in graph.edges:
            edge_x.extend([positions[u][0], positions[v][0], None])
            edge_y.extend([positions[u][1], positions[v][1], None])
        contacts = list(graph.nodes)
        fig = go.Figure([
            go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="skip",
                       line={"color": "rgba(110, 142, 175, .38)", "width": 1}),
            go.Scatter(
                x=[positions[node][0] for node in contacts],
                y=[positions[node][1] for node in contacts],
                text=contacts,
                customdata=[graph.nodes[node]["messages"] for node in contacts],
                marker={"color": "#45c8b7", "size": [8 + min(20, graph.degree(node)) for node in contacts],
                        "line": {"width": 1, "color": "#0d1828"}},
                mode="markers",
                hovertemplate="%{text}<br>%{customdata} messages<extra></extra>",
            ),
        ])
        fig.update_layout(
            height=height, showlegend=False, margin={"l": 8, "r": 8, "t": 8, "b": 8},
            xaxis={"visible": False}, yaxis={"visible": False},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig
