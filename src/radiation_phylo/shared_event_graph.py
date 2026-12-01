"""Labeled global network classes, independent of a chosen displayed backbone."""
import networkx as nx
from .shared_event_history import chart,leaves
import numpy as np


def history_graph(tree,event=None):
    """One rooted directed graph with every sampled leaf and one hybrid node."""
    n=len(leaves(tree));c=chart(tree,np.arange(1,n,dtype=float));g=nx.DiGraph()
    for i in range(2*n-1):g.add_node(i,label=str(i) if i<n else '*')
    for pair,parent in zip(c.children,c.parents):
        for child in pair:g.add_edge(int(parent),int(child))
    if event is not None:
        for name,mask in [('recipient',event['recipient_mask']),('donor',event['donor_mask'])]:
            matching=np.flatnonzero(c.masks==mask)
            if len(matching)!=1:raise ValueError('Event branch must exist in the displayed backbone')
            population=int(matching[0]);parents=list(g.predecessors(population))
            if len(parents)!=1:raise ValueError('Pulse must join distinct non-root branches')
            parent=parents[0];g.remove_edge(parent,population);g.add_node(name,label='*')
            g.add_edge(parent,name);g.add_edge(name,population)
        g.add_edge('donor','recipient')
    return g


def equivalent(a,b):
    return nx.is_isomorphic(a,b,node_match=lambda x,y:x['label']==y['label'])


def network_classes(records,trees):
    """Hash buckets accelerate exact directed, leaf-label-preserving matching."""
    cached={};graphs=[];buckets={};labels=[];representatives=[]
    for i,r in enumerate(records):
        e=r['event'];key=(r['tree'],None,None) if e is None else (r['tree'],e['recipient_mask'],e['donor_mask'])
        if key not in cached:
            graph=history_graph(trees[r['tree']],e)
            signature=nx.weisfeiler_lehman_graph_hash(graph,node_attr='label',iterations=5)
            label=next((k for k in buckets.get(signature,[]) if equivalent(graph,graphs[k])),None)
            if label is None:
                label=len(graphs);graphs.append(graph);representatives.append(i);buckets.setdefault(signature,[]).append(label)
            cached[key]=label
        labels.append(cached[key])
    return np.array(labels),graphs,representatives
