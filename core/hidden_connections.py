from collections import Counter
from itertools import combinations

import networkx as nx
import pandas as pd


class HiddenConnectionsEngine:
    """Report observed two-hop paths without assigning intent to the contacts."""

    def __init__(self):
        self.insights = []
        self.key_insight = ""

    def discover_connections(self, df: pd.DataFrame) -> list[dict]:
        direct = set()
        counts = Counter(df['from'])
        for sender, recipients in df[["from", "to"]].itertuples(index=False, name=None):
            addresses = [r for r in recipients.split(", ") if r and r != sender]
            counts.update(addresses)
            direct.update(tuple(sorted((sender, address))) for address in addresses)
        # Bound the path search to well-observed contacts while checking direct links archive-wide.
        people = [person for person, _ in counts.most_common(45)]
        graph = nx.Graph()
        graph.add_nodes_from(people)
        selected = set(people)
        graph.add_edges_from((u, v) for u, v in sorted(direct) if u in selected or v in selected)
        rows = []
        for u, v in combinations(people, 2):
            if tuple(sorted((u, v))) in direct:
                continue
            shared = sorted(nx.common_neighbors(graph, u, v))
            if shared:
                rows.append({
                    "Contact A": u, "Contact B": v,
                    "Shared contacts": len(shared), "Via": ", ".join(shared),
                })
        rows.sort(key=lambda row: (-row["Shared contacts"], row["Contact A"], row["Contact B"]))
        self.insights = rows[:20]
        self.key_insight = (
            "Two contacts share a path when both exchanged mail with at least one intermediary."
            if rows else "No indirect links were found among the most active contacts."
        )
        return self.insights
