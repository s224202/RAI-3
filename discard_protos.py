import argparse
import torch
from typing import Iterable, Optional
import torchvision.datasets as datasets
import torchvision.transforms as T

from ppnet.preprocess import mean, std

normalize = T.Normalize(mean=mean, std=std)

def _num_prototypes(model) -> int:
    # support both PPNet and wrapper modules
    if hasattr(model, 'num_prototypes'):
        return int(model.num_prototypes)
    elif hasattr(model, 'module') and hasattr(model.module, 'num_prototypes'):
        return int(model.module.num_prototypes)
    else:
        return int(model.prototype_vectors.size(0))


def _set_prototypes_to_inf(model, indices: Iterable[int], value: float = 1e9):
    """Set the prototype vectors at given indices to a large constant so they never activate.

    This avoids resizing/pruning the network and preserves last-layer shape.
    """
    # get direct parameter (support DataParallel wrappers)
    pv = getattr(model, 'prototype_vectors', None)
    if pv is None and hasattr(model, 'module'):
        pv = model.module.prototype_vectors

    if pv is None:
        raise AttributeError('model does not have prototype_vectors')

    with torch.no_grad():
        for idx in indices:
            pv.data[idx].fill_(value)


def discard_random_prototypes(model, num_to_discard: int, seed: Optional[int] = None, inplace: bool = True):
    """Randomly discard `num_to_discard` prototypes by setting their vectors to a large value.

    Args:
        model: PPNet instance (or wrapped in DataParallel)
        num_to_discard: number of prototypes to discard
        seed: optional random seed for reproducibility
        inplace: if False, operate on a shallow copy of the model's prototype_vectors

    Returns:
        indices discarded (list) and the model (modified in-place or same reference)
    """
    import random

    total = _num_prototypes(model)
    if num_to_discard <= 0:
        return [], model

    if num_to_discard >= total:
        indices = list(range(total))
    else:
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        indices = random.sample(range(total), num_to_discard)

    _set_prototypes_to_inf(model, indices)
    print(f"Randomly discarded prototypes: {sorted(indices)}")
    return indices, model


def discard_top_n_prototypes(model, num_to_discard: int, by: str = 'weight', data_loader: Optional[torch.utils.data.DataLoader] = None):
    """Discard top-n prototypes according to a metric.

    Metrics supported in `by`:
      - 'weight': use last_layer weight magnitude (sum of abs weights across classes)
      - 'norm': use L2 norm of prototype vectors
      - 'activation': requires `data_loader`: compute mean prototype activation over the dataset and take the highest

    Returns:
      indices discarded (list) and the model
    """
    total = _num_prototypes(model)
    if num_to_discard <= 0:
        return [], model

    if by == 'weight':
        # use last_layer weights: larger absolute connection indicates stronger influence
        lw = getattr(model, 'last_layer', None)
        if lw is None and hasattr(model, 'module'):
            lw = model.module.last_layer
        if lw is None:
            raise AttributeError('model has no last_layer to compute weight metric')
        # weight shape: (num_classes, num_prototypes)
        metric = torch.abs(lw.weight.data).sum(dim=0).cpu()
        # top-k by metric descending
        _, topk = torch.topk(metric, k=min(num_to_discard, total), largest=True)
        indices = topk.tolist()

    elif by == 'norm':
        pv = getattr(model, 'prototype_vectors', None)
        if pv is None and hasattr(model, 'module'):
            pv = model.module.prototype_vectors
        if pv is None:
            raise AttributeError('model does not have prototype_vectors')
        # compute vector norms
        metric = pv.data.view(pv.size(0), -1).norm(p=2, dim=1).cpu()
        _, topk = torch.topk(metric, k=min(num_to_discard, total), largest=True)
        indices = topk.tolist()

    elif by == 'activation':
        if data_loader is None:
            raise ValueError('data_loader must be provided when by=="activation"')
        model.eval()
        device = next(model.parameters()).device
        # accumulate activations (similarity) per prototype
        act_sum = torch.zeros(_num_prototypes(model), device='cpu')
        count = 0
        with torch.no_grad():
            for batch in data_loader:
                # support dataset returning (inputs, labels) or inputs only
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch
                x = x.to(device)
                _, min_distances = model(x)
                # convert distances to similarity using model.distance_2_similarity
                sim = model.distance_2_similarity(min_distances)
                act_sum += sim.sum(dim=0).cpu()
                count += sim.size(0)

        metric = act_sum / max(1, count)
        _, topk = torch.topk(metric, k=min(num_to_discard, total), largest=True)
        indices = topk.tolist()

    else:
        raise ValueError('unsupported metric for by: choose weight|norm|activation')

    _set_prototypes_to_inf(model, indices)
    print(f"Discarded top-{len(indices)} prototypes by='{by}': {sorted(indices)}")
    return indices, model


def compare_model_outputs(model_a, model_b, input_tensor: torch.Tensor):
    """Compare logits and prototype min-distances for a single input tensor.

    Returns a dict with L2 differences and per-prototype mean absolute diffs.
    """
    model_a.eval()
    model_b.eval()
    device = next(model_a.parameters()).device
    x = input_tensor.to(device)
    with torch.no_grad():
        logits_a, min_dist_a = model_a(x)
        logits_b, min_dist_b = model_b(x)

    logits_diff = (logits_a - logits_b).float()
    logits_l2 = torch.norm(logits_diff).item()
    # per-prototype mean absolute difference across batch
    min_dist_diff = (min_dist_a - min_dist_b).abs().mean(dim=0).cpu()

    return {
        'logits_l2': logits_l2,
        'per_prototype_mean_abs_diff': min_dist_diff,
    }


def _load_model(path: str):
    # helper that mirrors how models are saved in this repo
    m = torch.load(path, map_location='cpu')
    return m


def _save_model(model, path: str):
    torch.save(model, path)


def _cli():
    parser = argparse.ArgumentParser(description='Discard prototypes utilities')
    parser.add_argument('--model', type=str, required=True, help='path to model .pth')
    parser.add_argument('--out', type=str, default=None, help='optional output path')
    parser.add_argument('--mode', type=str, choices=['random', 'topn'], default='random')
    parser.add_argument('--n', type=int, default=5, help='number of prototypes to discard')
    parser.add_argument('--by', type=str, default='weight', choices=['weight', 'norm', 'activation'], help='metric for topn')
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    model = _load_model(args.model)

    if args.mode == 'random':
        discard_random_prototypes(model, args.n, seed=args.seed)
    else:
        discard_top_n_prototypes(model, args.n, by=args.by)

    if args.out:
        _save_model(model, args.out)
        print(f'Saved modified model to {args.out}')


if __name__ == '__main__':
    model = torch.load('saved_models/300push74.78.pth', weights_only=False)
    _set_prototypes_to_inf(model, list(range(501, 2000)))
    model.eval()
    correct = 0
    total = 0
    test_dataset = datasets.ImageFolder(
    "datasets/cub200/test",
    T.Compose([
        T.Resize(size=(224, 224)),
        T.ToTensor(),
        normalize,
    ]))
    test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=64, shuffle=False,
    num_workers=4, pin_memory=False)
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.cuda()
            labels = labels.cuda()
            outputs = model(images)
            _, predicted = torch.max(outputs[0], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f'Accuracy of the model on the test images: {100 * correct / total} %')
