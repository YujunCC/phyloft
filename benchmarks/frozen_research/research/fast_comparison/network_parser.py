"""Independent, label-preserving evaluation of rooted network structures."""
from pathlib import Path
from itertools import product
import json
import re
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def dump(path, value):
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode), encoding='utf8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def contract(graph):
    graph = graph.copy()
    again = True
    while again:
        again = False
        for v in list(graph):
            if graph.nodes[v]['label'] != '*': continue
            incoming, outgoing = list(graph.predecessors(v)), list(graph.successors(v))
            if len(outgoing) == 1 and len(incoming) <= 1:
                if incoming:
                    attrs = dict(graph[v][outgoing[0]])
                    graph.add_edge(incoming[0], outgoing[0], **attrs)
                graph.remove_node(v)
                again = True
                break
    return graph


def parse_network(text, *, effective=True):
    """Read extended Newick, including ::gamma, without using true labels."""
    text = text.strip()
    g = nx.DiGraph()
    cursor = 0
    hybrids = {}
    count = 0

    def visit():
        nonlocal cursor, count
        children = []
        if text[cursor] == '(':
            cursor += 1
            while True:
                children.append(visit())
                if text[cursor] == ')':
                    cursor += 1
                    break
                if text[cursor] != ',': raise ValueError('Malformed Newick')
                cursor += 1
        start = cursor
        while cursor < len(text) and text[cursor] not in ':,();': cursor += 1
        name = text[start:cursor].strip().strip("'\"")
        hybrid = re.search(r'#(?:[A-Za-z]+)?\d+', name)
        if hybrid:
            key = hybrid.group()
            if key not in hybrids:
                hybrids[key] = count
                count += 1
            v = hybrids[key]
        else:
            v = count
            count += 1
        label = name[1:] if re.fullmatch(r'U\d+', name) else '*'
        g.add_node(v, label=label)
        for child, inheritance in children:
            g.add_edge(v, child, inheritance=inheritance)
        start = cursor
        while cursor < len(text) and text[cursor] not in ',();': cursor += 1
        meta = text[start:cursor].split(':')
        inheritance = None
        if hybrid and len(meta) >= 4 and meta[-1]:
            inheritance = float(meta[-1])
        return v, inheritance

    visit()
    if not nx.is_directed_acyclic_graph(g): raise ValueError('Cyclic network')
    if effective:
        for a, b, d in list(g.edges(data=True)):
            if d['inheritance'] is not None and d['inheritance'] <= 1e-8:
                g.remove_edge(a, b)
    return contract(g)


def displayed_keys(graph):
    """Sets of rooted nontrivial clusters; compares both parental resolutions."""
    hybrids = [v for v in graph if graph.in_degree(v) > 1]
    answer = set()
    for choices in product(*[list(graph.predecessors(v)) for v in hybrids]):
        tree = graph.copy()
        for v, keep in zip(hybrids, choices):
            tree.remove_edges_from([(p, v) for p in list(tree.predecessors(v)) if p != keep])
        tree = contract(tree)
        labels = {d['label'] for v, d in tree.nodes(data=True) if tree.out_degree(v) == 0 and d['label'] != '*'}
        clusters = []
        for v in tree:
            group = frozenset(tree.nodes[w]['label'] for w in nx.descendants(tree, v) | {v}
                              if tree.out_degree(w) == 0 and tree.nodes[w]['label'] != '*')
            if 1 < len(group) < len(labels): clusters.append(tuple(sorted(group)))
        answer.add(tuple(sorted(set(clusters))))
    return frozenset(answer)


def evaluate_graph(graph, truth_graph, backbone_graph):
    match = nx.is_isomorphic(graph, truth_graph, node_match=lambda a, b: a['label'] == b['label'])
    return dict(exact_network=bool(match),
                exact_displayed_set=displayed_keys(graph) == displayed_keys(truth_graph),
                true_backbone_displayed=next(iter(displayed_keys(backbone_graph))) in displayed_keys(graph),
                hybrid_count=sum(graph.in_degree(v) > 1 for v in graph))


def validate_graph(graph, n, cap):
    labels = sorted(d['label'] for v, d in graph.nodes(data=True) if graph.out_degree(v) == 0)
    if labels != sorted(map(str, range(n))): raise ValueError(f'Unexpected terminal labels: {labels}')
    if sum(graph.in_degree(v) > 1 for v in graph) > cap: raise ValueError('Reticulation cap exceeded')
    if not nx.is_directed_acyclic_graph(graph): raise ValueError('Cyclic network')


def truth_graphs(folder):
    from radiation_phylo.multiscale_contact import restore_history
    from radiation_phylo.shared_event_graph import history_graph
    t = read(Path(folder)/'truth.json')
    chart, _ = restore_history(t['history'])
    return t, history_graph(chart.tree, t['event']), history_graph(chart.tree)
