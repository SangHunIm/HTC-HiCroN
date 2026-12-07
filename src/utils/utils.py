import torch


def multi_hot(batch_labels, label_size):
    """Converts a batch of label-index lists into multi-hot vectors.

    In hierarchical classification, special token indices such as the root and
    [END] may also appear in the multi-hot vector.

    Args:
        batch_labels: Per-sample label index lists. e.g., [[1, 2], [0, 1, 3, 4]]
        label_size: Size of the full label set (including special tokens for hierarchies).

    Returns:
        A (batch_size, label_size) multi-hot LongTensor.
    """
    batch_size = len(batch_labels)
    max_length = max([len(sample) for sample in batch_labels])
    # Pad every sample's label list to the same length so scatter_ can be applied at once.
    # (Empty samples are padded with 0; others repeat their first label, which is
    # idempotent under duplicate scatter.)
    aligned_batch_labels = []
    for sample_label in batch_labels:
        if sample_label:
            aligned_batch_labels.append(sample_label + (max_length - len(sample_label)) * [sample_label[0]])
        else:
            aligned_batch_labels.append([0] * max_length)
    aligned_batch_labels = torch.Tensor(aligned_batch_labels).long()
    batch_labels_multi_hot = torch.zeros(batch_size, label_size).scatter_(1, aligned_batch_labels, 1)
    # Empty samples were padded with [0], which turns on the [PAD] (index 0) bit via
    # scatter; clear those rows to remove the spurious positives.
    empty = [i for i, s in enumerate(batch_labels) if not s]
    if empty:
        batch_labels_multi_hot[empty] = 0
    return batch_labels_multi_hot.long()
