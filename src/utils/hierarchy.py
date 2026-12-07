import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from enum import Enum
import random
from anytree import Node
import json
import torch


class HierarchyNode(Node):
    """A node in the label hierarchy. Extends anytree.Node and caches path/depth/child indices.

    To unfold DAG (multi-parent) labels into a tree, the same label may be
    duplicated into multiple node instances.
    """

    def __init__(self, name, parent=None, children=None, **kwargs):
        super().__init__(name, parent, children, **kwargs)
        self.__children_ids = None
        self.__pathname = None
        self.__path = None
        self.__level = None

    def is_equal(self, other):
        # Name-based equality (accepts both node objects and strings).
        if hasattr(other, "name"):
            return self.name == other.name
        return self.name == other

    def __hash__(self):
        return hash(self.__pathname)

    @property
    def children_ids(self):
        # Label indices of the child nodes (computed lazily and cached).
        if self.__children_ids is None:
            if self.children is None:
                self.__children_ids = []
            else:
                self.__children_ids = [n.idx for n in self.children]
        return self.__children_ids

    @property
    def pathname(self):
        # Path string joining label names from the root to this node.
        if self.__pathname is None:
            self.__pathname = self.separator.join([n.name for n in self.path])
        return self.__pathname

    @property
    def path(self):
        # List of nodes on the root -> ... -> this node path.
        if self.__path is None:
            self.__path = list(super().path)
        return self.__path

    @property
    def level(self):
        # Depth (level) with the root at 1.
        if self.__level is None:
            self.__level = super().depth + 1
        return self.__level


class Frequent(Enum):
    """Label-frequency buckets (frequent/few-shot/zero-shot) for EURLEX57K."""
    NONE = -1
    COMMON = 0
    FEWSHOT = 1
    ZEROSHOT = 2


class Hierarchy:
    """Builds the full label hierarchy as a tree and holds everything needed to render sub-hierarchy sequences.

    Implements HiDEC's sub-hierarchy construction and linearization
    (Suppl., "Sub-Hierarchy Linearization").

    - Reads the node/edge files and builds the tree (DAGs are unfolded via duplicated nodes)
    - Precomputes label <-> index maps, ancestor/child/sibling indices, and target-label metric masks
    - render_for_dataset / render_for_expansion: produce sub-hierarchy sequence tensors for training/inference
    """

    def __init__(self, dataset_name, data_dir, target_labels,
                 hierarchy_node, hierarchy_tree, params=None):
        self.dataset_name = dataset_name
        data_dir = Path(data_dir)
        self.node_file = data_dir / hierarchy_node
        self.tree_file = data_dir / hierarchy_tree
        self.params = params

        self.freq = Frequent
        # label2nodes: label name -> list of nodes for that label (incl. duplicates)
        self.label2nodes = defaultdict(list)
        # label2idx: label name -> label index (special tokens reserved at 0-3)
        self.label2idx = {"[PAD]": 0, "(": 1, ")": 2, "[END]": 3}
        # [END] node: special node marking the end of a path (leaf confirmed)
        self.end = HierarchyNode(
            "[END]", desc="apply node to label", idx=self.label2idx["[END]"],
            is_target=False, end=None, frequent=self.freq.NONE
        )
        self.label2nodes["[END]"].append(self.end)
        sidx = max(self.label2idx.values()) + 1

        # Read the node file and create label nodes (label name + description).
        for i, line in enumerate(self.node_file.open().readlines()):
            name, desc = line.strip().split("\t")
            idx = sidx + i
            self.label2nodes[name].append(
                HierarchyNode(name, desc=desc, idx=idx, is_target=False,
                              end=None, frequent=self.freq.NONE)
            )
            self.label2idx[name] = idx

        # Build the adjacency list from the parent-child edge file.
        adj_list = defaultdict(list)
        for line in self.tree_file.open().readlines():
            parent, child = line.strip().split("\t")
            adj_list[parent].append(child)

        # Topological sort so that parents are always processed before children.
        order = []
        in_degree = defaultdict(int)
        for parent in adj_list:
            for child in adj_list[parent]:
                in_degree[child] += 1
        queue = [parent for parent in adj_list if in_degree[parent] == 0]

        while queue:
            parent = queue.pop(0)
            order.append(parent)
            for child in adj_list[parent]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        # Build the tree: for multi-parent (DAG) labels, duplicate the child node per parent.
        for parent in order:
            for child in adj_list[parent]:
                parent_nodes = self.label2nodes[parent]
                child_nodes = self.label2nodes[child]
                new_child_nodes = []
                child_node = child_nodes[0]
                for parent_node in parent_nodes:
                    if child_node.parent == None:
                        child_node.parent = parent_node
                    else:
                        new_child = HierarchyNode(
                            child_node.name, desc=child_node.desc, idx=child_node.idx,
                            is_target=False, end=None, frequent=child_node.frequent
                        )
                        new_child.parent = parent_node
                        new_child_nodes.append(new_child)
                child_nodes.extend(new_child_nodes)

        # idx2nodes: label index -> node list; grab the root node.
        self.idx2nodes = {n[0].idx: n for n in self.label2nodes.values()}
        self.root = self.idx2nodes[sidx][0]

        # idx2label: label index -> label name
        self.idx2label = {i: l for l, i in self.label2idx.items()}

        # Target (evaluated) labels and per-level/overall metric masks.
        target_labels = (data_dir / target_labels).open().readlines()
        target_labels = [l.strip() for l in target_labels]
        self.target_labels = target_labels

        self.target_label2idx = {}
        if dataset_name == "eurlex":
            # EURLEX57K: metric mask rows = per level + (frequent/few/zero) + overall.
            self.target_metric_mask = np.zeros(
                (self.root.height + 3 + 1, len(self.label2idx)), dtype=np.dtype(bool))
            if (data_dir / "label_freq.json").exists():
                label_freq = json.load((data_dir / "label_freq.json").open())
                for l in label_freq["frequent"].keys():
                    for node in self.label2nodes[l]:
                        node.frequent = self.freq.COMMON
                    self.target_metric_mask[-4][self.label2idx[l]] = True
                for l in label_freq["few-shot"].keys():
                    for node in self.label2nodes[l]:
                        node.frequent = self.freq.FEWSHOT
                    self.target_metric_mask[-3][self.label2idx[l]] = True
                for l in label_freq["zero-shot"].keys():
                    for node in self.label2nodes[l]:
                        node.frequent = self.freq.ZEROSHOT
                    self.target_metric_mask[-2][self.label2idx[l]] = True
        else:
            # Other datasets: metric mask rows = per level + overall.
            self.target_metric_mask = np.zeros(
                (self.root.height + 1, len(self.label2idx)), dtype=np.dtype(bool))

        # Attach an [END] child to each target label node (marks path termination)
        # and set its positions in the metric masks.
        for n in target_labels:
            self.target_label2idx[n] = self.label2idx[n]
            for node in self.label2nodes[n]:
                node.is_target = True
                node.end = HierarchyNode(
                    self.end.name, desc=self.end.desc, idx=self.end.idx,
                    is_target=False, end=None, frequent=self.end.frequent, parent=node
                )
                self.target_metric_mask[node.depth - 1][node.idx] = True
                self.target_metric_mask[-1][node.idx] = True

        self.idx2target_label = {v: k for k, v in self.target_label2idx.items()}

        # Materialize the cached pathname of every node instance.
        for nodes in self.label2nodes.values():
            for n in nodes:
                n.pathname

        self.label2nodes = dict(self.label2nodes)
        # props: hierarchy metadata referenced by the model (label count, depth, pad index).
        self.props = {}
        self.props["label"] = len(self.label2idx)
        self.props["depth"] = self.root.height + 1
        self.props["pad_idx"] = 0

        # Attributes extracted from each sub-hierarchy node for training/inference.
        self.attrs_train = {
            "tgt_input_ids": "idx",
            "tgt_level_ids": "level",
            "tgt_position": self._get_tgt_position_train,
            "tgt_mask": self._get_tgt_mask,
            "tgt_child": self._get_tgt_child_train,
            "tgt_child_num": self._get_tgt_child_num_train,
            "tgt_golden": self._get_tgt_golden_train,
        }
        self.attrs_inference = {
            "tgt_input_ids": "idx",
            "tgt_level_ids": "level",
            "tgt_position": self._get_tgt_position_inference,
            "tgt_mask": self._get_tgt_mask,
            "tgt_child": self._get_tgt_child_inference,
            "tgt_child_num": self._get_tgt_child_num_inference,
        }

    def _stop_condition(self, x):
        # A node with no children, or whose child is [END], cannot be expanded (no classification needed).
        return not x.children or x.children[0].is_equal(self.end)

    def _get_tgt_position_train(self, x, y):
        # Training: mark positions of nodes that need child classification (i.e., expandable).
        return not self._stop_condition(x)

    def _get_tgt_mask(self, x, y):
        # (current node, its path) pair used to build the self-attention mask.
        return (x, x.path)

    def _get_tgt_child_train(self, x, y):
        return [] if self._stop_condition(x) else x.children_ids

    def _get_tgt_child_num_train(self, x, y):
        return [] if self._stop_condition(x) else [len(x.children_ids)]

    def _get_tgt_golden_train(self, x, y):
        return [] if self._stop_condition(x) else x.children

    def _get_tgt_position_inference(self, x, y):
        # Inference: only mark expandable nodes at the current decoding depth (y).
        return False if self._stop_condition(x) else x.depth == y

    def _get_tgt_child_inference(self, x, y):
        return [] if x.depth != y or self._stop_condition(x) else x.children_ids

    def _get_tgt_child_num_inference(self, x, y):
        return [] if x.depth != y or self._stop_condition(x) else [len(x.children_ids)]

    def nodes2shns(self, labels, stage="TRAIN"):
        """Builds the sub-hierarchy node set (sh_nodes) and label nodes (label_nodes) from labels (names/indices/nodes)."""
        if not labels or isinstance(labels[0], HierarchyNode):
            label_nodes = labels
        else:
            try:
                label_nodes = [self.label2nodes[label] for label in labels]
            except:
                label_nodes = [self.idx2nodes[label] for label in labels]
            label_nodes = sum(label_nodes, [])

        if stage == "TRAIN":
            # Training: collect the [END] nodes of gold labels and their paths (incl. ancestors)
            # to form the gold sub-hierarchy.
            label_nodes = [n.end for n in label_nodes]
            sh_nodes = list(set(sum([l.path for l in label_nodes], [])))
        else:
            # Inference: build the sub-hierarchy from the nodes expanded so far (start from the root if empty).
            if len(labels) == 0:
                label_nodes = [self.root]
            sh_nodes = list(set(sum([l.path for l in label_nodes], [])))
            for node in sh_nodes:
                if node.children and node.children[0].is_equal(self.end):
                    sh_nodes.append(node.end)
                    label_nodes.append(node.end)

        label_nodes = sorted(label_nodes, key=lambda x: x.pathname)
        sh_nodes = sorted(sh_nodes, key=lambda x: x.pathname)

        return {"sh_nodes": sh_nodes, "label_nodes": label_nodes, "stage": stage}

    def render_for_dataset(self, labels, stage="TRAIN"):
        # Dataset-side rendering: labels -> dict of sub-hierarchy sequence tensor ingredients.
        source = self.nodes2shns(labels, stage=stage)
        return self._render_attrs(source)

    def render_for_expansion(self, labels, stage: int = 0):
        # Inference-time expansion: expanded nodes -> next-step inputs + predicted node indices.
        source = self.nodes2shns(labels, stage=stage)
        return self._render_attrs_for_expansion(source)

    def _select_nodes(self, source):
        """Sub-hierarchy nodes used for rendering — during training, use the augmented set if negatives exist."""
        if source["stage"] == "TRAIN" and "sh_nodes_with_neg" in source:
            return source["sh_nodes_with_neg"]
        return source["sh_nodes"]

    def _extract_attrs(self, source, nodes):
        """Extracts model input attributes (tgt_*) from sub-hierarchy nodes (mask excluded)."""
        stage = source["stage"]
        attrnames = self.attrs_train if stage == "TRAIN" else self.attrs_inference

        result = {}
        for key, attrname in attrnames.items():
            get_attr = lambda node: attrname(node, stage) if callable(attrname) else getattr(node, attrname, "")
            result[key] = [get_attr(node) for node in nodes if not node.is_equal(self.end)]
        result["tgt_child"] = sum(result["tgt_child"], [])
        result["tgt_child_num"] = sum(result["tgt_child_num"], [])
        if stage == "TRAIN":
            # Golden labels: whether each parent's child is included in the gold sub-hierarchy.
            tgt_golden = [[n in source["sh_nodes"] for n in s] for s in result["tgt_golden"]]
            result["tgt_golden"] = sum(tgt_golden, [])
        return result

    def _build_ancestral_mask(self, result):
        """Ancestral mask of HiDEC, Eq. (1) of the main paper (True = blocked).

        Each node may only attend to the nodes on its own root-to-label path."""
        mask = result["tgt_mask"]
        return [[node not in path_nodes for node, _ in mask] for _, path_nodes in mask]

    def _render_attrs(self, source):
        """Extracts model input attributes (tgt_*) from sub-hierarchy nodes and builds the ancestral mask."""
        nodes = self._select_nodes(source)
        result = self._extract_attrs(source, nodes)
        result["tgt_mask"] = self._build_ancestral_mask(result)
        return result

    def _render_attrs_for_expansion(self, source):
        result = self._render_attrs(source)
        # Indices of parent nodes terminated by [END] at this step (leaf confirmed) = predicted labels.
        result["pred_node_idxs"] = [n.parent.idx for n in source["sh_nodes"]
                                    if n.name == self.end.name]
        return result, source

    def _build_node_order(self):
        """Flattens all nodes in BFS order (deterministic; used for the negative pool / orphan consistency check).

        Guarantees that parents appear before children; the top-down orphan
        filtering in curriculum negative sampling relies on this order.
        """
        nodes_list = []
        seen = {self.root.idx}
        q = deque([self.root])
        while q:
            node = q.popleft()
            if not node.is_equal(self.end):
                nodes_list.append(node)
            if node.children:
                for child in sorted(node.children, key=lambda x: x.idx):
                    if child.idx not in seen:
                        seen.add(child.idx)
                        q.append(child)
        self.all_nodes = nodes_list

    def _pairwise_tree_distance(self, nodes):
        """Computes the tree-distance matrix between sub-hierarchy node instances (DAG-safe).

        Input to the learnable tree-distance bias b_dist of the cross-path mask,
        Eq. (2) of the main paper ("Cross-path Mask").

        dist(u, v) = depth(u) + depth(v) - 2 * depth(LCA). The LCA is found as
        the common prefix of the two nodes' actual root-to-node paths. Even for
        duplicated DAG nodes sharing the same idx, each instance uses its own
        path/depth, so distances are correct per parent path.

        Returns: [len(nodes), len(nodes)] long tensor.
        """
        paths = [n.path for n in nodes]
        depths = [len(p) - 1 for p in paths]
        n = len(nodes)
        dm = torch.zeros((n, n), dtype=torch.long)
        for i in range(n):
            pi, di = paths[i], depths[i]
            for j in range(i + 1, n):
                pj, dj = paths[j], depths[j]
                common = 0
                for a, b in zip(pi, pj):
                    if a is b:        # same instance (common ancestor)
                        common += 1
                    else:
                        break
                d = di + dj - 2 * (common - 1)   # depth(LCA) = common - 1
                dm[i, j] = d
                dm[j, i] = d
        return dm


class HiCroNHierarchy(Hierarchy):
    """Core of HiCroN (main paper, "Cross-path Mask" and "Curriculum Negative
    Sampling with Positive Path Masking").

    - Negative pool N^d = V \\ V^d; sample n_t = floor(neg_p * |N^d|) labels uniformly
    - Top-down consistency check: keep a sampled node only if its parent is the root,
      a gold node, or an already-kept sampled node (removes orphan nodes)
    - cross_path_mask: builds the cross-path mask M^cp, Eq. (2)
      (each node attends only to nodes at or above its own depth)
    - path_mask_prob: Positive Path Masking, Eq. (3) — additionally blocks nodes on
      other gold paths with probability p_mask (cascading to descendants) so the model
      learns robustness to missing gold paths at inference time
    - tgt_is_positive: per-node positive/negative flags for the dual-space
      structural contrastive objective, Eq. (4)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Precompute the BFS node order for the negative pool / orphan filtering
        # (distances are computed per sample).
        self._build_node_order()

    def get_negative_node(self, source, neg_p):
        # 1. Gold nodes V^d (positive labels and their ancestors)
        pos_nodes = set(source['sh_nodes'])
        pos_ids = {n.idx for n in pos_nodes}

        # 2. Negative pool N^d = V \ V^d
        neg_pool = [n for n in self.all_nodes if n.idx not in pos_ids]

        # 3. Uniformly sample n_t = floor(neg_p * |N^d|) labels
        num_negs = int(len(neg_pool) * neg_p)
        num_negs = max(0, min(num_negs, len(neg_pool)))
        if num_negs > 0:
            sampled_neg = random.sample(neg_pool, k=num_negs)
        else:
            sampled_neg = []

        # 4. Top-down consistency check (BFS order): a child is kept only if its
        #    parent is kept (removes orphan nodes).
        active_ids = pos_ids.union({n.idx for n in sampled_neg})
        consistent_nodes = []
        consistent_ids = set()
        for node in self.all_nodes:
            if node.idx in active_ids:
                if node.parent is None:  # root
                    consistent_nodes.append(node)
                    consistent_ids.add(node.idx)
                elif node.parent.idx in consistent_ids:
                    consistent_nodes.append(node)
                    consistent_ids.add(node.idx)
                elif node.idx in pos_ids:
                    consistent_nodes.append(node)
                    consistent_ids.add(node.idx)
        return consistent_nodes

    def render_for_dataset(self, labels, stage="TRAIN", neg_p=0.0):
        source = self.nodes2shns(labels, stage=stage)
        if stage == "TRAIN":
            neg = self.get_negative_node(source, neg_p)
            sh_nodes_set = set(source["sh_nodes"])
            neg_set = set(neg)
            combined = list(sh_nodes_set.union(neg_set))
            combined = sorted(combined, key=lambda x: x.pathname)
            source["sh_nodes_with_neg"] = combined
        return self._render_attrs(source)

    def _cross_path_enabled(self):
        # Reads the paper-terminology key cross_path_mask (falls back to the older key full_mask).
        v = getattr(self.params, 'cross_path_mask', None)
        if v is None:
            v = getattr(self.params, 'full_mask', None)
        return bool(v)

    def _render_attrs(self, source):
        stage = source["stage"]
        nodes_all = self._select_nodes(source)
        result = self._extract_attrs(source, nodes_all)
        nodes = [n for n in nodes_all if not n.is_equal(self.end)]

        # tgt_mask: cross-path (M^cp) if cross_path_mask is enabled, otherwise ancestral.
        if self._cross_path_enabled():
            result["tgt_mask"] = self._build_cross_path_mask(nodes, source)
        else:
            result["tgt_mask"] = self._build_ancestral_mask(result)

        # Tree-distance bias (b_dist) input: computed per sample from sub-hierarchy
        # node instances (DAG-safe).
        if self.params.use_distance:
            result["distance_matrix"] = self._pairwise_tree_distance(nodes)

        # For contrastive learning: mark whether each node is positive (gold).
        if stage == "TRAIN" and "sh_nodes_with_neg" in source:
            pos_node_idxs = {n.idx for n in source["sh_nodes"]}
            result["tgt_is_positive"] = [n.idx in pos_node_idxs for n in nodes]

        return result

    def _build_cross_path_mask(self, nodes, source):
        """Cross-path mask M^cp, Eq. (2) (+ positive path masking, Eq. (3), during training). True = blocked.

        Cross-path (Eq. (2)): each node attends only to nodes at or above its own
        depth (blocked when `target.level > current.level`); the b_dist term of
        Eq. (2) is added inside the decoder from `distance_matrix`.
        Positive path masking (Eq. (3); training, multi-path documents only): nodes
        on other gold paths are additionally blocked with probability p_mask,
        cascading the block to their (sub-hierarchy) descendants to simulate
        missing paths at inference.
        """
        # If path_mask_prob == False (or not training / single-path), use the plain cross-path mask.
        path_mask_prob = self.params.path_mask_prob
        positive_paths = []
        if path_mask_prob and source["stage"] == "TRAIN":
            # label_nodes are [END] nodes; .path is root -> ... -> parent -> END.
            positive_paths = [set(n.path) for n in source["label_nodes"]]

        if len(positive_paths) <= 1:
            # No positive path masking needed — pure cross-path mask.
            return [[target.level > current.level for target in nodes] for current in nodes]

        node_set = set(nodes)
        # Descendant sets (within the sub-hierarchy) — used for the blocking cascade.
        descendants_of = {
            n: {m for m in nodes if n in m.path and m is not n}
            for n in nodes
        }

        mask = []
        for current in nodes:
            # Nodes on gold paths that `current` does not belong to.
            other_path_nodes = set()
            for p in positive_paths:
                if current not in p:
                    other_path_nodes |= p
            other_path_nodes &= node_set
            other_path_nodes -= set(current.path)

            # Stochastically block other-path nodes + cascade the block to their descendants.
            initially_masked = {t for t in other_path_nodes if random.random() < path_mask_prob}
            cascade_added = set()
            for masked_node in initially_masked:
                cascade_added |= (descendants_of[masked_node] & other_path_nodes)
            all_extra_masked = initially_masked | cascade_added

            mask.append([
                (target.level > current.level) or (target in all_extra_masked)
                for target in nodes
            ])
        return mask


# hierarchy.name in the config -> hierarchy class
hierarchy_cls_dict = {
    "default": Hierarchy,            # HiDEC (ancestral mask, no negatives)
    "hicron": HiCroNHierarchy,   # HiCroN: curriculum NS + positive path masking
}


def get_hierarchy(cfg):
    """Creates the hierarchy object per config, or loads it from cache (construction is expensive)."""
    cls_name = cfg.name
    params = cfg.params

    dataset_name = cfg.dataset_name
    data_dir = cfg.data_dir
    target_labels = cfg.target_labels
    hierarchy_node = cfg.hierarchy_node
    hierarchy_tree = cfg.hierarchy_tree

    hierarchy_cls = hierarchy_cls_dict[cls_name]

    hierarchy_cache_path = Path(data_dir) / "hierarchy_cache"
    if not hierarchy_cache_path.exists():
        hierarchy_cache_path.mkdir(parents=True, exist_ok=True)

    cache_path = hierarchy_cache_path / f"cached_hierarchy_{dataset_name}_{cls_name}.pt"

    hierarchy = None
    if cache_path.exists():
        try:
            print(f"Load Hierarchy from {cache_path}")
            loaded_obj = torch.load(cache_path, weights_only=False)
            if isinstance(loaded_obj, dict):
                raise TypeError("Cached file contains dict, expected Hierarchy object")
            if not hasattr(loaded_obj, "end"):
                raise AttributeError("Cached hierarchy is missing 'end' attribute.")
            hierarchy = loaded_obj
            # Refresh the cached object with the params of the current run.
            hierarchy.params = params
        except Exception as e:
            print(f"Failed to load cached hierarchy: {e}. Regenerating...")
            hierarchy = None

    if hierarchy is None:
        hierarchy = hierarchy_cls(
            dataset_name, data_dir, target_labels,
            hierarchy_node, hierarchy_tree, params=params
        )
        print(f"Save Hierarchy to {cache_path}")
        torch.save(hierarchy, cache_path)

    return hierarchy
