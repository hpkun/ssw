"""同刻节点与当前连接故障。"""
from .air_simulation import Fault, affected_tasks, apply_faults

__all__ = ["Fault", "affected_tasks", "apply_faults"]
