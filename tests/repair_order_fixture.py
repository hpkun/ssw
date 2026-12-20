"""Two targets competing for one healthy S resource."""

from ssw.experiments.common.candidate_catalog import CandidateCatalog
from ssw.models import (CombatLoop, DirectedEdge, NetworkDefinition,
                        NetworkState, ResourceNode, TargetNode)
from ssw.topology import edge_id


def capacity_conflict_case():
    nodes = (TargetNode("T1", (0, 0), 1.0), TargetNode("T2", (0, 0), 3.0))
    for kind, names in (("S", ("S1", "S2", "S3")),
                        ("D", ("D1", "D2")), ("I", ("I1", "I2"))):
        nodes += tuple(ResourceNode(name, kind, (0, 0), .8, 100, 1,
                                    2, 1, 1.5,
                                    100 if kind == "D" else None)
                       for name in names)
    paths = (("T1", "S1", "D1", "I1", "T1"),
             ("T2", "S2", "D2", "I2", "T2"),
             ("T1", "S3", "D1", "I1", "T1"),
             ("T2", "S3", "D2", "I2", "T2"))
    edges = {}
    loops = []
    for path in paths:
        edge_ids = []
        for relation, source, target in zip(("TS", "SD", "DI", "IT"),
                                            path, path[1:]):
            eid = edge_id(relation, source, target)
            edges[eid] = DirectedEdge(eid, source, target, relation, 0,
                                      None if relation in ("TS", "IT") else 1.0)
            edge_ids.append(eid)
        loops.append(CombatLoop("CL1:" + ":".join(path), path[0], "CL1",
                                path, tuple(edge_ids)))
    old1, old2, new1, new2 = loops
    initial_edges = frozenset(edges)
    network = NetworkDefinition(nodes, tuple(edges.values()), initial_edges)
    state = NetworkState(0, frozenset(node.node_id for node in nodes),
                         frozenset((*old1.resources, *old2.resources)),
                         frozenset(eid for eid, edge in edges.items()
                                   if edge.relation not in ("TS", "IT")),
                         initial_edges, (("T1", old1), ("T2", old2)))
    catalog = CandidateCatalog({"T1": (new1,), "T2": (new2,)}, {}, False, None)
    return network, state, catalog, new1, new2
