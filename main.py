import argparse
import copy
import csv
import json
import math
import os
import random
import secrets
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from .Data import load_dataset
    from .Net import GraphSage
    from .causal_sampling import cs_sampling, prepare_sampling_features
except ImportError:
    from Data import load_dataset
    from Net import GraphSage
    from causal_sampling import cs_sampling, prepare_sampling_features


def resolve_run_seeds(num_runs=10, explicit_seeds=None, master_seed=None):
    if explicit_seeds is not None:
        if master_seed is not None:
            raise ValueError("Use either --seeds or --master-seed, not both")
        if isinstance(explicit_seeds, str):
            explicit_seeds = [explicit_seeds]
        seeds = [
            int(value.strip())
            for item in explicit_seeds
            for value in str(item).split(",")
            if value.strip()
        ]
        if not seeds or len(set(seeds)) != len(seeds) or any(
            value < 0 or value >= 2**32 for value in seeds
        ):
            raise ValueError("Use distinct seeds in [0, 2**32)")
        return seeds, None
    num_runs = int(num_runs)
    if not 1 <= num_runs <= 2**32:
        raise ValueError("num_runs must be positive and at most 2**32")
    master = secrets.randbits(64) if master_seed is None else int(master_seed)
    if master < 0:
        raise ValueError("master seed must be nonnegative")
    seeds = random.Random(master).sample(range(2**32), num_runs)
    return seeds, master


def describe_run_seeds(seeds, master_seed):
    prefix = f"master_seed={master_seed}; " if master_seed is not None else ""
    return prefix + "seeds=" + ",".join(map(str, seeds))


def coalition_evaluations(degree, fanout, cooperative_m):
    degree = int(degree)
    fanout = int(fanout)
    cooperative_m = int(cooperative_m)
    if degree <= fanout or degree <= 0:
        return 0
    if cooperative_m < 1:
        raise ValueError("cooperative_m must be positive")
    effective_m = min(cooperative_m, degree)
    return degree * math.comb(degree - 1, effective_m - 1)


def audit_degree_distribution(data, dataset, fanouts, cooperative_nums):
    degrees = np.fromiter(
        (len(data.adjacency_dict.get(i, [])) for i in range(len(data.x))),
        dtype=np.int64,
        count=len(data.x),
    )
    if degrees.size == 0:
        raise ValueError("The loaded graph contains no nodes")
    print(f"Dataset: {dataset}")
    print(f"Nodes: {len(degrees):,}")
    print(f"Edges (undirected degree sum / 2): {int(degrees.sum() // 2):,}")
    print(
        "Degree min/mean/median/p90/p95/p99/max: "
        f"{degrees.min()}/{degrees.mean():.3f}/"
        f"{np.median(degrees):.1f}/{np.percentile(degrees, 90):.1f}/"
        f"{np.percentile(degrees, 95):.1f}/{np.percentile(degrees, 99):.1f}/"
        f"{degrees.max()}"
    )
    print(
        "Split sizes (train/val/test): "
        f"{int(np.asarray(data.train_mask).sum()):,}/"
        f"{int(np.asarray(data.val_mask).sum()):,}/"
        f"{int(np.asarray(data.test_mask).sum()):,}"
    )
    for layer, (fanout, cooperative_m) in enumerate(
        zip(fanouts, cooperative_nums), start=1
    ):
        counts = [
            coalition_evaluations(degree, fanout, cooperative_m)
            for degree in degrees
        ]
        nonzero = [int(value) for value in counts if value]
        total = sum(nonzero)
        max_count = max(nonzero, default=0)
        active_nodes = len(nonzero)
        print(f"Layer {layer}: fanout={fanout}, M={cooperative_m}")
        print(f"  Nodes requiring CoCa enumeration: {active_nodes:,}")
        print(f"  Nodes not requiring enumeration: {len(degrees) - active_nodes:,}")
        print(
            "  Exact candidate-coalition evaluations for one all-node pass: "
            f"{total:,}"
        )
        print(f"  Maximum evaluations for one central node: {max_count:,}")
        top = sorted(
            (
                (int(degrees[index]), int(counts[index]), index)
                for index in range(len(degrees))
                if counts[index]
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:10]
        if top:
            print("  Top 10 (degree, evaluations, node_id):")
            for degree, evaluations, node_id in top:
                print(
                    f"    {degree:>8,}  {evaluations:>24,}  {node_id:>10,}"
                )


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def normalize_features(x):
    x = np.asarray(x, dtype=np.float32)
    sums = x.sum(axis=1, keepdims=True)
    sums = np.where(np.abs(sums) < 1e-12, 1.0, sums)
    return x / sums


def parse_int_list(text):
    return [int(v.strip()) for v in str(text).split(",") if v.strip()]


def tensorize(features, node_sets, masks, device):
    n = len(features)
    node_tensors = []
    for index in node_sets:
        rows = features[np.minimum(index, n - 1)].copy()
        rows[index == n] = 0
        node_tensors.append(torch.from_numpy(rows).float().to(device))
    mask_tensors = [torch.from_numpy(mask).float().to(device) for mask in masks]
    return node_tensors, mask_tensors


def _validate_masks(data, n):
    train_mask = np.asarray(data.train_mask, dtype=bool)
    val_mask = np.asarray(data.val_mask, dtype=bool)
    test_mask = np.asarray(data.test_mask, dtype=bool)
    if any(mask.shape != (n,) for mask in (train_mask, val_mask, test_mask)):
        raise ValueError("Invalid split-mask shape")
    if (
        np.any(train_mask & val_mask)
        or np.any(train_mask & test_mask)
        or np.any(val_mask & test_mask)
    ):
        raise ValueError("Train, validation and test masks must be disjoint")
    train_index = np.flatnonzero(train_mask)
    val_index = np.flatnonzero(val_mask)
    test_index = np.flatnonzero(test_mask)
    if min(train_index.size, val_index.size, test_index.size) == 0:
        raise ValueError("Training, validation and test sets must be nonempty")
    return train_index, val_index, test_index


def evaluate_split(model, data, index, x, sampling_features, fanouts,
                   cooperative_nums, eval_batch_size, device, seed):
    





    model.eval()
    pad_node = int(x.shape[0])
    
    
    rng = np.random.default_rng((int(seed) + 4000037) % (2**32 - 1))
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, index.size, int(eval_batch_size)):
            batch_nodes = index[start:start + int(eval_batch_size)]
            node_sets, masks = cs_sampling(
                batch_nodes, fanouts, data.adjacency_dict,
                sampling_features, cooperative_nums, rng, pad_node
            )
            node_tensors, mask_tensors = tensorize(x, node_sets, masks, device)
            logits = model(node_tensors, mask_tensors)
            
            labels = torch.as_tensor(
                np.asarray(data.y[batch_nodes]), dtype=torch.long, device=device
            )
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(batch_nodes.size)
    return correct / max(total, 1)


def train_once(
    data, seed, fanouts, cooperative_nums, hidden_dim, epochs,
    batches_per_epoch, batch_size, eval_batch_size, lr, weight_decay, device,
    train_features=None, test_features=None, evaluate_test=True,
    return_details=False,
):
    







    if any(int(v) <= 0 for v in (
        hidden_dim, epochs, batches_per_epoch, batch_size, eval_batch_size
    )):
        raise ValueError("Training dimensions and iteration counts must be positive")
    if (
        not fanouts or len(fanouts) != len(cooperative_nums)
        or any(int(v) <= 0 for v in list(fanouts) + list(cooperative_nums))
    ):
        raise ValueError("Positive fanouts and cooperative sizes are required for each layer")

    set_seed(seed)
    raw_train = data.x if train_features is None else np.asarray(train_features)
    raw_test = raw_train if test_features is None else np.asarray(test_features)
    if raw_train.shape != data.x.shape or raw_test.shape != data.x.shape:
        raise ValueError("Feature views must have the original node order and shape")

    x = normalize_features(raw_train)
    x_test = x if raw_test is raw_train else normalize_features(raw_test)
    train_sampling_features = prepare_sampling_features(raw_train)
    test_sampling_features = (
        train_sampling_features if raw_test is raw_train
        else prepare_sampling_features(raw_test)
    )

    train_index, val_index, test_index = _validate_masks(data, x.shape[0])
    train_labels = np.asarray(data.y[train_index])
    if (
        train_labels.ndim != 1
        or not np.issubdtype(train_labels.dtype, np.integer)
        or np.any(train_labels < 0)
    ):
        raise ValueError("Training labels must be nonnegative integer class IDs")
    num_classes = int(train_labels.max()) + 1

    hidden_dims = [int(hidden_dim)] * (len(fanouts) - 1) + [num_classes]
    model = GraphSage(int(x.shape[1]), hidden_dims, fanouts).to(device)
    optimizer = optim.Adam(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    criterion = nn.CrossEntropyLoss().to(device)
    pad_node = int(x.shape[0])
    batch_rng = np.random.default_rng((int(seed) + 1000003) % (2**32 - 1))
    train_sampling_rng = np.random.default_rng((int(seed) + 2000003) % (2**32 - 1))

    best_val_accuracy = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(1, int(epochs) + 1):
        model.train()
        for _ in range(int(batches_per_epoch)):
            batch_nodes = batch_rng.choice(
                train_index,
                size=int(batch_size),
                replace=train_index.size < int(batch_size),
            )
            node_sets, masks = cs_sampling(
                batch_nodes, fanouts, data.adjacency_dict,
                train_sampling_features, cooperative_nums,
                train_sampling_rng, pad_node,
            )
            node_tensors, mask_tensors = tensorize(x, node_sets, masks, device)
            labels = torch.as_tensor(
                np.asarray(data.y[batch_nodes]), dtype=torch.long, device=device
            )
            logits = model(node_tensors, mask_tensors)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_accuracy = evaluate_split(
            model, data, val_index, x, train_sampling_features,
            fanouts, cooperative_nums, eval_batch_size, device, seed,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = float(val_accuracy)
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected")
    model.load_state_dict(best_state)

    test_accuracy = None
    if evaluate_test:
        test_accuracy = evaluate_split(
            model, data, test_index, x_test, test_sampling_features,
            fanouts, cooperative_nums, eval_batch_size, device,
            (int(seed) + 7919) % (2**32 - 1),
        )

    if return_details:
        return {
            "test_accuracy": test_accuracy,
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
        }
    if evaluate_test:
        return float(test_accuracy)
    return float(best_val_accuracy)


def select_hyperparameters(data, candidate_configs, seeds, base_config,
                           device, train_features=None):
    






    if not candidate_configs:
        raise ValueError("candidate_configs must contain at least one configuration")
    summaries = []
    for config in candidate_configs:
        params = dict(base_config)
        params.update(config)
        scores = []
        for seed in seeds:
            result = train_once(
                data=data,
                seed=seed,
                device=device,
                train_features=train_features,
                test_features=train_features,
                evaluate_test=False,
                return_details=True,
                **params,
            )
            scores.append(result["best_val_accuracy"])
        summaries.append((float(np.mean(scores)), dict(config)))
    summaries.sort(key=lambda item: item[0], reverse=True)
    return summaries[0][1], summaries


def load_feature_view(directory, seed):
    if directory is None:
        return None
    return np.load(
        os.path.join(directory, f"seed_{int(seed)}.npy"),
        allow_pickle=False,
    )


def run(args):
    data = load_dataset(args.dataset, args.data_root)
    fanouts = parse_int_list(args.fanouts)
    cooperative_nums = parse_int_list(args.cooperative_m)
    if len(cooperative_nums) == 1:
        cooperative_nums = cooperative_nums * len(fanouts)
    if len(fanouts) != len(cooperative_nums):
        raise ValueError("fanouts and cooperative_m must have the same number of layers")
    if args.audit_degrees:
        audit_degree_distribution(data, args.dataset, fanouts, cooperative_nums)
        return
    seeds, master_seed = resolve_run_seeds(args.num_runs, args.seeds, args.master_seed)
    if (args.feature_dir or args.test_feature_dir) and args.seeds is None and args.master_seed is None:
        raise ValueError("Precomputed feature views require explicit --seeds or their original --master-seed")
    print(describe_run_seeds(seeds, master_seed), flush=True)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    
    
    config = dict(fanouts=fanouts, cooperative_nums=cooperative_nums,
                  hidden_dim=args.hidden_dim, epochs=args.epochs,
                  batches_per_epoch=args.batches_per_epoch, batch_size=args.batch_size,
                  eval_batch_size=args.eval_batch_size, lr=args.lr,
                  weight_decay=args.weight_decay)
    if args.validation_configs is not None:
        if args.feature_dir or args.test_feature_dir:
            raise ValueError("Select hyperparameters on the clean graph before using precomputed perturbations")
        with open(args.validation_configs, encoding="utf-8") as f:
            candidates = json.load(f)
        if not isinstance(candidates, list) or not candidates or any(
            not isinstance(c, dict) or not set(c).issubset(config) for c in candidates
        ):
            raise ValueError("Expected a nonempty JSON list of candidate configuration dictionaries")
        best_config, _ = select_hyperparameters(data, candidates, seeds, config, device)
        config.update(best_config)
        print("Selected by validation only:", json.dumps(config), flush=True)
    rows = []
    for run_index, seed in enumerate(seeds, start=1):
        result = train_once(
            data=data, seed=seed, device=device, **config,
            train_features=load_feature_view(args.feature_dir, seed),
            test_features=load_feature_view(args.test_feature_dir, seed),
            return_details=True,
        )
        row = {
            "run": int(run_index), "seed": int(seed),
            "accuracy": float(result["test_accuracy"]),
            "best_val_accuracy": float(result["best_val_accuracy"]),
            "best_epoch": int(result["best_epoch"]),
        }
        rows.append(row)
        print(json.dumps(row))
    values = np.asarray([row["accuracy"] for row in rows], dtype=np.float64)
    summary = {
        "dataset": args.dataset,
        "num_runs": len(seeds),
        "seeds": seeds,
        "master_seed": master_seed,
        "mean_accuracy": float(values.mean()),
        "std_accuracy": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        **config,
    }
    with open(os.path.join(args.output_dir, f"{args.dataset}_per_run_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.output_dir, f"{args.dataset}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["cora", "citeseer", "pubmed", "coauthor-cs", "ogbn-arxiv"],
        default="cora",
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--audit-degrees", action="store_true")
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", default=None,
                        help="Replay explicit seeds (space- or comma-separated)")
    parser.add_argument("--master-seed", type=int, default=None,
                        help="Reproduce a randomly generated run-seed list")
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--test-feature-dir", default=None)
    parser.add_argument("--fanouts", default="10,10")
    parser.add_argument("--cooperative-m", default="10,10")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batches-per-epoch", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--validation-configs", default=None,
                        help="Optional JSON list of candidate hyperparameter dictionaries (validation only)")
    parser.add_argument("--output-dir", default="results")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
