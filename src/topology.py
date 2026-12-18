"""四组 0/1 可达矩阵与 D 层桥接稀疏索引。"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .models import FunctionalResource, KillWebNetwork, Target


def _covers(target: Target, resource: FunctionalResource, host_position) -> bool:
    if target.position is None or host_position is None or resource.effective_range_km is None:
        return True
    return hypot(target.position[0] - host_position[0],
                 target.position[1] - host_position[1]) <= resource.effective_range_km + 1e-9


@dataclass(frozen=True)
class SDITTopology:
    network: KillWebNetwork
    target_ids: tuple[str, ...]
    s_ids: tuple[str, ...]
    d_ids: tuple[str, ...]
    i_ids: tuple[str, ...]
    B_TS: np.ndarray
    B_SD: np.ndarray
    B_DI: np.ndarray
    B_IT: np.ndarray
    target_index: Mapping[str, int]
    s_index: Mapping[str, int]
    d_index: Mapping[str, int]
    i_index: Mapping[str, int]
    s_for_target: Mapping[str, tuple[str, ...]]
    i_for_target: Mapping[str, tuple[str, ...]]
    d_for_s: Mapping[str, tuple[str, ...]]
    i_for_d: Mapping[str, tuple[str, ...]]
    s_for_d: Mapping[str, tuple[str, ...]]
    _counts: Mapping[str, int]

    def candidate_chain_counts(self) -> dict[str, int]:
        return dict(self._counts)

    def closed(self, target_id: str, s_id: str, d_id: str, i_id: str) -> bool:
        try:
            k = self.target_index[target_id]
            s = self.s_index[s_id]
            d = self.d_index[d_id]
            i = self.i_index[i_id]
        except KeyError:
            return False
        return bool(self.B_TS[k, s] and self.B_SD[s, d]
                    and self.B_DI[d, i] and self.B_IT[i, k])


def build_topology(network: KillWebNetwork) -> SDITTopology:
    nodes = {n.node_id: n for n in network.nodes}
    by_type = {kind: tuple(r for r in network.resources if r.resource_type == kind)
               for kind in ("S", "D", "I")}
    s_resources, d_resources, i_resources = (by_type[k] for k in ("S", "D", "I"))
    targets = network.targets
    active = {r.resource_id: r.available and nodes[r.host_id].alive
              for r in network.resources}
    links = {(link.source, link.target) for link in network.links
             if link.enabled and nodes[link.source].alive and nodes[link.target].alive}
    ts = np.zeros((len(targets), len(s_resources)), dtype=np.int64)
    sd = np.zeros((len(s_resources), len(d_resources)), dtype=np.int64)
    di = np.zeros((len(d_resources), len(i_resources)), dtype=np.int64)
    it = np.zeros((len(i_resources), len(targets)), dtype=np.int64)
    for k, target in enumerate(targets):
        for j, resource in enumerate(s_resources):
            if active[resource.resource_id] and _covers(
                    target, resource, nodes[resource.host_id].position):
                ts[k, j] = 1
        for j, resource in enumerate(i_resources):
            if active[resource.resource_id] and _covers(
                    target, resource, nodes[resource.host_id].position):
                it[j, k] = 1
    for s, sr in enumerate(s_resources):
        if not active[sr.resource_id]:
            continue
        for d, dr in enumerate(d_resources):
            if active[dr.resource_id] and (sr.host_id == dr.host_id
                                            or (sr.host_id, dr.host_id) in links):
                sd[s, d] = 1
    for d, dr in enumerate(d_resources):
        if not active[dr.resource_id]:
            continue
        for i, ir in enumerate(i_resources):
            if active[ir.resource_id] and (dr.host_id == ir.host_id
                                            or (dr.host_id, ir.host_id) in links):
                di[d, i] = 1
    # 桥接矩阵预计算，查询每个目标的候选数只需读取缓存。
    left = ts @ sd
    right = di @ it
    counts = np.einsum("kd,dk->k", left, right, optimize=True)
    for matrix in (ts, sd, di, it):
        matrix.setflags(write=False)
    s_ids = tuple(r.resource_id for r in s_resources)
    d_ids = tuple(r.resource_id for r in d_resources)
    i_ids = tuple(r.resource_id for r in i_resources)
    target_ids = tuple(t.target_id for t in targets)
    s_for_target = {tid: tuple(s_ids[j] for j in np.flatnonzero(ts[k]))
                    for k, tid in enumerate(target_ids)}
    i_for_target = {tid: tuple(i_ids[j] for j in np.flatnonzero(it[:, k]))
                    for k, tid in enumerate(target_ids)}
    d_for_s = {rid: tuple(d_ids[j] for j in np.flatnonzero(sd[k]))
               for k, rid in enumerate(s_ids)}
    i_for_d = {rid: tuple(i_ids[j] for j in np.flatnonzero(di[k]))
               for k, rid in enumerate(d_ids)}
    s_for_d = {rid: tuple(s_ids[j] for j in np.flatnonzero(sd[:, k]))
               for k, rid in enumerate(d_ids)}
    return SDITTopology(
        network, target_ids, s_ids, d_ids, i_ids, ts, sd, di, it,
        MappingProxyType({rid: j for j, rid in enumerate(target_ids)}),
        MappingProxyType({rid: j for j, rid in enumerate(s_ids)}),
        MappingProxyType({rid: j for j, rid in enumerate(d_ids)}),
        MappingProxyType({rid: j for j, rid in enumerate(i_ids)}),
        MappingProxyType(s_for_target), MappingProxyType(i_for_target),
        MappingProxyType(d_for_s), MappingProxyType(i_for_d),
        MappingProxyType(s_for_d),
        MappingProxyType({tid: int(counts[k]) for k, tid in enumerate(target_ids)}),
    )
