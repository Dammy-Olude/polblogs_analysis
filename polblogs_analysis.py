import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ---------------------- Loading ----------------------
def load_polblogs() -> nx.DiGraph:
    """
    Read Datasets/polblogs.gml.
    If duplicate edges cause NetworkX to error, fall back to a dedup-parsing path.
    Keep the graph directed (that's what PolBlogs is).
    """
    gml_path = Path(__file__).parent / "Datasets" / "polblogs.gml"
    if not gml_path.exists():
        raise FileNotFoundError(f"Couldn't find polblogs.gml at: {gml_path}")

    # try the normal reader first
    try:
        return nx.read_gml(gml_path, label="label")
    except nx.NetworkXError as e:
        if "duplicated" not in str(e):
            raise  # some other parsing issue

    # ---- fallback: deduplicate edges while reading ----
    nodes = {}           # id(int) -> label(str or int)
    edges = set()        # set of (src_id, tgt_id) to drop duplicates
    in_node = in_edge = False
    nid = label = src = tgt = None

    with open(gml_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line == "node [":
                in_node, nid, label = True, None, None
                continue
            if line == "edge [":
                in_edge, src, tgt = True, None, None
                continue
            if line == "]":
                if in_node and nid is not None:
                    nodes[nid] = label if label is not None else nid
                if in_edge and src is not None and tgt is not None:
                    edges.add((src, tgt))  # set() removes duplicates
                in_node = in_edge = False
                continue

            if in_node:
                if line.startswith("id "):
                    nid = int(line.split()[1])
                elif line.startswith("label "):
                    label = line.split(" ", 1)[1].strip('"')
            elif in_edge:
                if line.startswith("source "):
                    src = int(line.split()[1])
                elif line.startswith("target "):
                    tgt = int(line.split()[1])

    G = nx.DiGraph()
    for nid, lbl in nodes.items():
        G.add_node(lbl)
    for u, v in edges:
        G.add_edge(nodes[u], nodes[v])

    # drop self-loops just in case
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


# ---------------------- Helpers ----------------------
def degree_distribution(G):
    """Return degree array and {degree:count} for the graph *as given* (DiGraph or Graph)."""
    if G.is_directed():
        degs = np.array([d for _, d in G.degree()])
    else:
        degs = np.array([d for _, d in G.degree()])
    vals, counts = np.unique(degs, return_counts=True)
    return degs, dict(zip(vals.tolist(), counts.tolist()))


def directed_scc_stats(G: nx.DiGraph):
    """
    For a directed graph: compute stats on the largest strongly connected component (SCC).
    Diameter is computed as the maximum shortest-path distance within that SCC.
    """
    if G.number_of_nodes() == 0:
        return dict(wcc_size=0, scc_size=0, scc_avg_path_length=float("nan"), scc_diameter=float("nan"))

    # WCC on the undirected projection
    Gw = G.to_undirected()
    wcc_nodes = max(nx.connected_components(Gw), key=len)
    wcc_size = len(wcc_nodes)

    # SCC on the directed graph
    scc_nodes = max(nx.strongly_connected_components(G), key=len)
    Gs = G.subgraph(scc_nodes).copy()
    scc_size = Gs.number_of_nodes()

    # Average path length & diameter inside the SCC (directed distances)
    # (NetworkX doesn't have diameter for DiGraph; compute manually)
    all_lengths = []
    for u, lengths in nx.all_pairs_shortest_path_length(Gs):
        all_lengths.extend(lengths.values())
    apspl = float(np.mean(all_lengths)) if all_lengths else float("nan")
    diam = int(max(all_lengths)) if all_lengths else float("nan")

    return dict(wcc_size=wcc_size, scc_size=scc_size,
                scc_avg_path_length=apspl, scc_diameter=diam)


def undirected_cc_stats(G: nx.Graph):
    """For an undirected graph, SCC=WCC=largest connected component (CC)."""
    if G.number_of_nodes() == 0:
        return dict(wcc_size=0, scc_size=0, scc_avg_path_length=float("nan"), scc_diameter=float("nan"))

    cc_nodes = max(nx.connected_components(G), key=len)
    Gbig = G.subgraph(cc_nodes).copy()
    apspl = nx.average_shortest_path_length(Gbig)
    diam = nx.diameter(Gbig)
    return dict(wcc_size=Gbig.number_of_nodes(),
                scc_size=Gbig.number_of_nodes(),
                scc_avg_path_length=apspl,
                scc_diameter=diam)


# ---------------------- Stats/printing ----------------------
def print_report(G):
    directed = G.is_directed()
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)

    # Average clustering: works for both Graph and DiGraph
    avg_clust = nx.average_clustering(G.to_undirected()) if directed else nx.average_clustering(G)

    # Component stats
    comp = directed_scc_stats(G) if directed else undirected_cc_stats(G)

    # Degree distribution (total degree even if directed)
    degrees, hist = degree_distribution(G)

    # Centralities
    if directed:
        in_deg = dict(G.in_degree())
        out_deg = dict(G.out_degree())
        deg_cent = dict(G.degree())  # total degree, for plotting sizes
        # Betweenness on directed graph
        btw_cent = nx.betweenness_centrality(G, normalized=True)
        top2_in = sorted(in_deg.items(), key=lambda x: x[1], reverse=True)[:2]
        top2_out = sorted(out_deg.items(), key=lambda x: x[1], reverse=True)[:2]
    else:
        deg_cent = dict(G.degree())
        btw_cent = nx.betweenness_centrality(G, normalized=True)
        top2_deg = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:2]

    # ---- Print report ----
    print(f"Directed: {directed}")
    print(f"Node: {n}")
    print(f"Edges: {m}")
    print(f"Edge Density: {density:.3f}")

    print("Degree distribution:")
    for k in sorted(hist):
        print(f"  degree {k}: {hist[k]} node(s)")

    print(f"Average clustering coefficient: {avg_clust:.3f}")
    print(f"Number of nodes in strongly connected component (SCC): {comp['scc_size']}")
    print(f"Number of nodes in weakly connected component (WCC): {comp['wcc_size']}")
    print(f"Average path length in SCC: {comp['scc_avg_path_length']:.3f}")
    print(f"Diameter of SCC: {comp['scc_diameter']}")

    if directed:
        print("\nNotion of centrality by in-degree (top 2):")
        for u, v in top2_in:
            print(f"  node {u}: in-degree = {v}")
        print("\nNotion of centrality by out-degree (top 2):")
        for u, v in top2_out:
            print(f"  node {u}: out-degree = {v}")
    else:
        print("\nNotion of centrality by degree (top 2):")
        for u, v in top2_deg:
            print(f"  node {u}: degree = {v}")

    print("\nNotion of centrality by betweenness (top 2):")
    top2_betw = sorted(btw_cent.items(), key=lambda x: x[1], reverse=True)[:2]
    for u, v in top2_betw:
        print(f"  node {u}: betweenness = {v:.6f}")

    return degrees, (deg_cent if not directed else dict(G.degree())), btw_cent


# ---------------------- Plots ----------------------
def plot_network(G, betweenness, out_png="polblogs_network.png"):
    """Plot; node size by degree (total), color by betweenness. Arrows if directed."""
    pos = nx.spring_layout(G.to_undirected(), seed=42)  # layout on undirected for stability
    degs = np.array([d for _, d in G.degree()])
    sizes = 120 + 18 * degs
    colors = [betweenness[n] for n in G.nodes()]

    plt.figure(figsize=(10, 8))
    nodes = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap="viridis")
    if G.is_directed():
        nx.draw_networkx_edges(G, pos, arrows=False, alpha=0.25)  # lighter, uncluttered
    else:
        nx.draw_networkx_edges(G, pos, alpha=0.25)
    nx.draw_networkx_labels(G, pos, font_size=7)
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label("Betweenness centrality")
    plt.title("PolBlogs Network — size=degree, color=betweenness")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


def plot_degree_distribution(degrees, out_prefix="polblogs_degree"):
    """Linear histogram + log–log CCDF."""
    plt.figure(figsize=(6, 4))
    bins = range(int(degrees.min()), int(degrees.max()) + 2)
    plt.hist(degrees, bins=bins, edgecolor="k")
    plt.xlabel("Degree")
    plt.ylabel("Frequency")
    plt.title("Degree Distribution (linear)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_linear.png", dpi=300)
    plt.show()

    vals, counts = np.unique(degrees, return_counts=True)
    ccdf = 1 - np.cumsum(counts) / counts.sum()
    plt.figure(figsize=(6, 4))
    plt.loglog(vals, ccdf, marker="o", linestyle="none")
    plt.xlabel("Degree (log)")
    plt.ylabel("CCDF (log)")
    plt.title("Degree Distribution (log–log CCDF)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loglog.png", dpi=300)
    plt.show()


# ---------------------- Communities (visual) ----------------------
def plot_louvain_communities(G, out_png="polblogs_communities.png"):
    """
    Louvain works on undirected graphs; use the undirected projection for coloring.
    """
    try:
        from community import community_louvain
    except Exception:
        print("Install community-louvain to plot communities:  pip install python-louvain")
        return

    Gu = G.to_undirected()
    part = community_louvain.best_partition(Gu, random_state=42)
    pos = nx.spring_layout(Gu, seed=42)
    colors = [part[n] for n in Gu.nodes()]

    plt.figure(figsize=(10, 8))
    nx.draw_networkx(
        Gu, pos,
        node_color=colors, cmap="tab10",
        with_labels=True, font_size=7,
        node_size=350, edge_color="#cccccc"
    )
    plt.title("PolBlogs — Louvain communities (undirected projection)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


# ---------------------- Main ----------------------
def main():
    G = load_polblogs()
    degrees, deg_cent, btw_cent = print_report(G)

    # Plots
    plot_network(G, btw_cent, out_png="polblogs_network.png")
    plot_degree_distribution(degrees, out_prefix="polblogs_degree")

    # Optional (nice for the report)
    plot_louvain_communities(G, out_png="polblogs_communities.png")


if __name__ == "__main__":
    main()