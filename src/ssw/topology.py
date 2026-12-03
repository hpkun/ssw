"""内部可用资源与有向一步邻接索引。"""

from dataclasses import dataclass

from .models import Network, Node, Resource, Task, resource_covers_task


@dataclass(frozen=True)
class AvailableTopology:
    nodes: dict[str, Node]
    resources: dict[str, Resource]
    by_type: dict[str, tuple[str, ...]]
    by_node: dict[str, dict[str, tuple[str, ...]]]
    outgoing: dict[str, frozenset[str]]
    incoming: dict[str, frozenset[str]]
    reachable_d: dict[str, tuple[str, ...]]
    reachable_a: dict[str, tuple[str, ...]]

    def covers(self, resource_id: str, task: Task) -> bool:
        resource = self.resources[resource_id]
        return resource_covers_task(self.nodes[resource.node_id], resource, task)

    def connected(self, left: str, right: str,
                  removed: tuple[str, str] | None = None) -> bool:
        source = self.resources[left].node_id
        target = self.resources[right].node_id
        return source == target or (target in self.outgoing[source]
                                    and (source, target) != removed)


def build_available_topology(network: Network) -> AvailableTopology:
    """自环代表同节点协作；外部边仅保留两端存活且启用的有向连接。"""
    alive_nodes = {node.node_id: node for node in network.nodes if node.alive}
    alive = set(alive_nodes)
    available = {r.resource_id: r for r in network.resources
                 if r.available and r.node_id in alive}
    grouped: dict[str, dict[str, list[str]]] = {
        node_id: {kind: [] for kind in ("S", "D", "A")} for node_id in alive}
    by_type_lists = {kind: [] for kind in ("S", "D", "A")}
    for resource in available.values():
        grouped[resource.node_id][resource.function_type].append(resource.resource_id)
        by_type_lists[resource.function_type].append(resource.resource_id)
    by_node = {node_id: {kind: tuple(sorted(ids)) for kind, ids in kinds.items()}
               for node_id, kinds in grouped.items()}
    by_type = {kind: tuple(sorted(ids)) for kind, ids in by_type_lists.items()}
    outgoing_sets = {node_id: {node_id} for node_id in alive}
    incoming_sets = {node_id: {node_id} for node_id in alive}
    for link in network.links:
        if link.enabled and link.source in alive and link.target in alive:
            outgoing_sets[link.source].add(link.target)
            incoming_sets[link.target].add(link.source)
    reachable_d = {
        node_id: tuple(sorted(rid for neighbor in neighbors
                              for rid in by_node[neighbor]["D"]))
        for node_id, neighbors in outgoing_sets.items()}
    reachable_a = {
        node_id: tuple(sorted(rid for neighbor in neighbors
                              for rid in by_node[neighbor]["A"]))
        for node_id, neighbors in outgoing_sets.items()}
    return AvailableTopology(
        alive_nodes, available, by_type, by_node,
        {node_id: frozenset(neighbors) for node_id, neighbors in outgoing_sets.items()},
        {node_id: frozenset(neighbors) for node_id, neighbors in incoming_sets.items()},
        reachable_d, reachable_a)
