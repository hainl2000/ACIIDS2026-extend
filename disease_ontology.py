"""Disease Ontology: the graph, the ancestor matrix of a split's diseases and the disease-family groups of a graph."""
import networkx as nx
import numpy as np
import obonet

import config


def load_disease_ontology_graph():
    """obonet MultiDiGraph of DISEASE_ONTOLOGY_OBO_PATH: nodes are DOID ids, edges go child -> parent, keyed by relation."""
    return obonet.read_obo(config.DISEASE_ONTOLOGY_OBO_PATH)


def build_disease_ancestor_matrix(disease_names, disease_ontology_graph):
    """(n_diseases, n_diseases): 1.0 at [j, k] when disease k is an is_a ancestor of disease j; dataset diseases only."""
    is_a_graph = nx.DiGraph([(child_name, parent_name) for child_name, parent_name, relation
                             in disease_ontology_graph.edges(keys=True) if relation == "is_a"])
    disease_index_by_name = {disease_name: disease_index for disease_index, disease_name in enumerate(disease_names)}
    disease_ancestor_matrix = np.zeros((len(disease_names), len(disease_names)))
    for disease_index, disease_name in enumerate(disease_names):
        for ancestor_name in (nx.descendants(is_a_graph, disease_name) if disease_name in is_a_graph else ()):
            if ancestor_name in disease_index_by_name:
                disease_ancestor_matrix[disease_index, disease_index_by_name[ancestor_name]] = 1.0
    return disease_ancestor_matrix


def build_disease_family_groups(lncrna_disease_adjacency, disease_names, disease_ontology_graph):
    """[[(lncrna_index, disease_index), ...], ...]: per lncRNA, its known diseases joined by direct Disease-Ontology
    edges (any relation), one group per connected component (as the old repo's build_eval_splits.py)."""
    disease_family_groups = []
    for lncrna_index in range(lncrna_disease_adjacency.shape[0]):
        known_disease_indices = np.flatnonzero(lncrna_disease_adjacency[lncrna_index])
        family_graph = nx.Graph()
        family_graph.add_nodes_from(known_disease_indices)
        known_disease_index_by_name = {disease_names[disease_index]: disease_index
                                       for disease_index in known_disease_indices}
        for disease_name, disease_index in known_disease_index_by_name.items():
            if disease_name in disease_ontology_graph:
                for parent_name in disease_ontology_graph.successors(disease_name):
                    if parent_name in known_disease_index_by_name:
                        family_graph.add_edge(disease_index, known_disease_index_by_name[parent_name])
        disease_family_groups += [[(lncrna_index, disease_index) for disease_index in component]
                                  for component in nx.connected_components(family_graph)]
    return disease_family_groups
