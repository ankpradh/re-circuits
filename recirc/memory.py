"""Graph algorithms for pending-buffer and pending-information growth."""

from collections import deque
from typing import TYPE_CHECKING, Iterable, Mapping

import recirc.constants as const
from recirc.common import ProductState

if TYPE_CHECKING:
    from recirc.product import ProductAnalysis


class MemoryAnalysis:
    """Apply DFA graph criteria to an explicit product."""

    def __init__(self, product: "ProductAnalysis") -> None:
        self.product = product

    def rejecting_graph(self, live_only: bool = False) -> dict[ProductState, list[ProductState]]:
        reachable = set(self.product.transitions)
        rejecting = {state for state in reachable if not self.product.accepts(state)}
        
        if live_only:
            reverse: dict[ProductState, list[ProductState]] = {
                state: [] for state in reachable
            }
            
            for state, row in self.product.transitions.items():
                for successor in row.values():
                    reverse[successor].append(state)
            
            accepting = reachable - rejecting
            can_reach_accepting = set(accepting)
            queue = deque(accepting)
            
            while queue:
                for predecessor in reverse[queue.popleft()]:
                    if predecessor not in can_reach_accepting:
                        can_reach_accepting.add(predecessor)
                        queue.append(predecessor)
            
            rejecting &= can_reach_accepting
        
        return {
            state: [
                target
                for target in self.product.transitions[state].values()
                if target in rejecting
            ]
            for state in rejecting
        }

    @staticmethod
    def _components(graph: Mapping[ProductState, list[ProductState]]) -> list[set[ProductState]]:
        """Iterative Kosaraju decomposition (avoids Python recursion limits)."""
        reverse: dict[ProductState, list[ProductState]] = {state: [] for state in graph}
        for state, successors in graph.items():
            for target in successors:
                reverse[target].append(state)
        
        seen: set[ProductState] = set()
        order: list[ProductState] = []
        
        for start in graph:
            if start in seen:
                continue
            seen.add(start)
            stack = [(start, iter(graph[start]))]
            
            while stack:
                state, successors = stack[-1]
                target = next(successors, None)
                
                if target is None:
                    order.append(state)
                    stack.pop()
                
                elif target not in seen:
                    seen.add(target)
                    stack.append((target, iter(graph[target])))
        
        components: list[set[ProductState]] = []
        seen.clear()
        
        for start in reversed(order):
            if start in seen:
                continue
            
            component = {start}
            seen.add(start)
            stack = [start]
            
            while stack:
                for target in reverse[stack.pop()]:
                    if target not in seen:
                        seen.add(target)
                        component.add(target)
                        stack.append(target)
            
            components.append(component)
        
        return components

    @staticmethod
    def _topological_order(graph: Mapping[object, Iterable[object]]) -> list[object]:
        indegree = {state: 0 for state in graph}
        for successors in graph.values():
            for target in successors:
                indegree[target] += 1
        
        queue = deque(state for state, degree in indegree.items() if degree == 0)
        order = []
        
        while queue:
            state = queue.popleft()
            order.append(state)
            
            for target in graph[state]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        
        return order

    def buffer_bound(self) -> int | None:
        """Least uniform pending-buffer bound, or None when unbounded."""
        graph = self.rejecting_graph()
        order = self._topological_order(graph)
        
        if len(order) != len(graph):
            return None
        
        nonempty = {
            target
            for row in self.product.transitions.values()
            for target in row.values()
        }
        
        longest = {state: 1 if state in nonempty else 0 for state in graph}
        
        for state in order:
            if longest[state]:
                for target in graph[state]:
                    longest[target] = max(longest[target], longest[state] + 1)
        
        return max(longest.values(), default=0)

    def memory_growth(self) -> tuple[str, int | None]:
        """Return (state-bit regime, polynomial degree if logarithmic)."""
        graph = self.rejecting_graph(live_only=True)
        components = self._components(graph)
        
        if not components:
            return const.GROWTH_BOUNDED, None
        
        index = {state: i for i, group in enumerate(components) for state in group}
        cyclic = {
            i
            for i, group in enumerate(components)
            if len(group) > 1 or any(state in graph[state] for state in group)
        }
        
        if not cyclic:
            return const.GROWTH_BOUNDED, None
        
        for i in cyclic:
            group = components[i]
            for state in group:
                internal_out = sum(target in group for target in graph[state])
                if internal_out != 1:
                    return const.GROWTH_LINEAR, None
        
        dag: dict[int, set[int]] = {i: set() for i in range(len(components))}
        for state, successors in graph.items():
            for target in successors:
                if index[state] != index[target]:
                    dag[index[state]].add(index[target])
        
        degree = {i: int(i in cyclic) for i in dag}
        for i in self._topological_order(dag):
            for target in dag[i]:
                degree[target] = max(degree[target], degree[i] + int(target in cyclic))
        
        return const.GROWTH_LOGARITHMIC, max(degree.values())
