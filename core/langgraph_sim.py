from typing import Callable, Dict, Optional, Tuple, Any


class State:
    def __init__(self, data: Optional[Dict[str, Any]] = None):
        self.data = data or {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class Node:
    def __init__(self, name: str, handler: Callable[[State, str], Tuple[str, Optional[str]]]):
        self.name = name
        self.handler = handler

    def run(self, state: State, message: str) -> Tuple[str, Optional[str]]:
        return self.handler(state, message)


class Graph:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.start_node: Optional[str] = None

    def add_node(self, node: Node):
        self.nodes[node.name] = node

    def set_start(self, name: str):
        self.start_node = name

    def step(self, current: Optional[str], state: State, message: str) -> Tuple[str, Optional[str]]:
        """
        Run one node based on current node name (or start) with the incoming message.
        Returns (response_text, next_node_name)
        """
        node_name = current or self.start_node
        if not node_name:
            raise RuntimeError("Start node not set")
        node = self.nodes.get(node_name)
        if not node:
            raise RuntimeError(f"Unknown node: {node_name}")
        return node.run(state, message)
