























from itertools import combinations
from math import comb
import numpy as np

KERNEL_BANDWIDTH = 1.0


def _unique_neighbors(neighbor_table, sid):
    return np.asarray(
        list(dict.fromkeys(
            int(v) for v in neighbor_table.get(int(sid), [])
            if int(v) != int(sid)
        )),
        dtype=np.int64,
    )


def _softmax(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    shifted = values - np.max(values)
    exp_values = np.exp(np.clip(shifted, -700.0, 700.0))
    total = exp_values.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(values.size, 1.0 / values.size, dtype=np.float64)
    return exp_values / total


def prepare_sampling_features(features):
    
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not np.all(np.isfinite(features)):
        raise ValueError("Expected a finite two-dimensional feature matrix")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(norms > 0, norms, 1.0)


def _gaussian_kernel_values(v_t, context_nodes, sampling_features):
    
    context_nodes = np.asarray(context_nodes, dtype=np.int64)
    if context_nodes.size == 0:
        return np.empty(0, dtype=np.float64)
    differences = (
        sampling_features[context_nodes].astype(np.float64)
        - sampling_features[int(v_t)].astype(np.float64)
    )
    distance_sq = np.einsum("ij,ij->i", differences, differences)
    return np.exp(
        -distance_sq / (2.0 * KERNEL_BANDWIDTH ** 2)
    )


def _conditional_kde_probability(v_t, context_nodes, sampling_features, M):
    
    context_nodes = np.asarray(context_nodes, dtype=np.int64)
    M = int(M)
    if M < 1:
        raise ValueError("M must be positive")
    floor = 1.0 / M
    if context_nodes.size == 0:
        return floor
    values = _gaussian_kernel_values(v_t, context_nodes, sampling_features)
    return max(float(values.mean()), floor)


def _causal_weight(v_t, context_nodes, sampling_features, M):
    
    p_hat = _conditional_kde_probability(
        v_t, context_nodes, sampling_features, M
    )
    return 1.0 / (int(M) * p_hat)


def _marginal_causal_contribution(v_r, v_t, S_j, sampling_features, M):
    S_j = tuple(int(v) for v in S_j)
    with_vr = S_j + (int(v_r),)
    return (
        _causal_weight(v_t, with_vr, sampling_features, M)
        - _causal_weight(v_t, S_j, sampling_features, M)
    )


def cs_backdoor(v_r, candidate_nodes, M, sampling_features):
    








    candidate_nodes = np.asarray(
        list(dict.fromkeys(
            int(v) for v in candidate_nodes if int(v) != int(v_r)
        )),
        dtype=np.int64,
    )
    T = int(candidate_nodes.size)
    if T == 0:
        return np.empty(0, dtype=np.float64)
    if int(M) < 1:
        raise ValueError("M must be positive")
    M = min(int(M), T)
    coalition_size = M - 1

    
    coefficient = 1.0 / (M * comb(T, M))
    cooperative_weights = np.zeros(T, dtype=np.float64)
    feature_matrix = np.asarray(sampling_features)
    x_r = feature_matrix[int(v_r)].astype(np.float64)
    floor = 1.0 / M

    for index, v_t in enumerate(candidate_nodes):
        remaining = candidate_nodes[candidate_nodes != v_t]
        x_t = feature_matrix[int(v_t)].astype(np.float64)

        
        diff_remaining = feature_matrix[remaining].astype(np.float64) - x_t
        dist_remaining = np.einsum(
            "ij,ij->i", diff_remaining, diff_remaining
        )
        k_remaining = np.exp(
            -dist_remaining / (2.0 * KERNEL_BANDWIDTH ** 2)
        )
        diff_center = x_r - x_t
        k_center = float(np.exp(
            -np.dot(diff_center, diff_center)
            / (2.0 * KERNEL_BANDWIDTH ** 2)
        ))

        value = 0.0
        if coalition_size == 0:
            
            p_without = floor
            p_with = max(k_center, floor)
            delta = 1.0 / (M * p_with) - 1.0 / (M * p_without)
            value = coefficient * delta
        else:
            for coalition in combinations(range(T - 1), coalition_size):
                kernel_sum = sum(float(k_remaining[j]) for j in coalition)
                p_without = max(kernel_sum / coalition_size, floor)
                p_with = max((kernel_sum + k_center) / M, floor)
                delta = (
                    1.0 / (M * p_with)
                    - 1.0 / (M * p_without)
                )
                value += coefficient * delta
        cooperative_weights[index] = value

    return cooperative_weights


def _pad(selected, fanout, pad_node):
    selected = np.asarray(selected, dtype=np.int64)
    mask = np.ones(selected.size, dtype=np.float32)
    if selected.size < int(fanout):
        padding = int(fanout) - selected.size
        selected = np.concatenate([
            selected,
            np.full(padding, int(pad_node), dtype=np.int64),
        ])
        mask = np.concatenate([
            mask, np.zeros(padding, dtype=np.float32)
        ])
    return selected, mask


def sampling(src_nodes, sample_num, neighbor_table, sampling_features, M,
             rng, pad_node):
    results = []
    masks = []
    for sid in np.asarray(src_nodes, dtype=np.int64):
        if int(sid) == int(pad_node):
            selected = np.full(
                int(sample_num), int(pad_node), dtype=np.int64
            )
            mask = np.zeros(int(sample_num), dtype=np.float32)
        else:
            candidates = _unique_neighbors(neighbor_table, sid)
            if candidates.size <= int(sample_num):
                selected, mask = _pad(candidates, int(sample_num), pad_node)
            else:
                cooperative_weights = cs_backdoor(
                    int(sid), candidates, int(M), sampling_features
                )
                probabilities = _softmax(cooperative_weights)
                selected = rng.choice(
                    candidates,
                    size=int(sample_num),
                    replace=False,
                    p=probabilities,
                )
                mask = np.ones(int(sample_num), dtype=np.float32)
        results.append(selected)
        masks.append(mask)

    if not results:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return np.concatenate(results), np.concatenate(masks)


def cs_sampling(src_nodes, sample_nums, neighbor_table, sampling_features,
                cooperative_nums, rng, pad_node):
    sample_nums = [int(v) for v in sample_nums]
    if np.isscalar(cooperative_nums):
        cooperative_nums = [int(cooperative_nums)] * len(sample_nums)
    cooperative_nums = [int(v) for v in cooperative_nums]
    if len(sample_nums) != len(cooperative_nums):
        raise ValueError(
            "sample_nums and cooperative_nums must have the same length"
        )
    if not sample_nums or any(
        v <= 0 for v in sample_nums + cooperative_nums
    ):
        raise ValueError("Fanouts and cooperative sizes must be positive")
    if np.ndim(sampling_features) != 2 or pad_node != len(sampling_features):
        raise ValueError(
            "Expected node feature matrix and pad_node equal to node count"
        )

    sampling_result = [np.asarray(src_nodes, dtype=np.int64)]
    mask_result = []
    for layer, fanout in enumerate(sample_nums):
        sampled, mask = sampling(
            sampling_result[layer],
            fanout,
            neighbor_table,
            sampling_features,
            cooperative_nums[layer],
            rng,
            pad_node,
        )
        sampling_result.append(sampled)
        mask_result.append(mask)
    return sampling_result, mask_result


multihop_sampling = cs_sampling
