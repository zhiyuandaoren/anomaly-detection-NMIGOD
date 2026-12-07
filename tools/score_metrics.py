"""Ranking metrics shared by the held-out ablation experiments."""


def rank_metrics(scores, labels):
    ordered = sorted(zip(scores, labels), key=lambda pair: -pair[0])
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Evaluation set needs both classes")
    seen_pos = seen_neg = 0
    auc_num = ap = 0.0
    index = 0
    while index < len(ordered):
        next_index = index + 1
        while next_index < len(ordered) and ordered[next_index][0] == ordered[index][0]:
            next_index += 1
        group_pos = sum(label for _, label in ordered[index:next_index])
        group_neg = next_index - index - group_pos
        auc_num += group_pos * (negatives - seen_neg - group_neg / 2)
        seen_pos += group_pos
        seen_neg += group_neg
        ap += (group_pos / positives) * (seen_pos / (seen_pos + seen_neg))
        index = next_index
    return auc_num / (positives * negatives), ap


def top_f1(scores, labels, count):
    count = max(1, min(len(scores), count))
    chosen = set(sorted(range(len(scores)), key=lambda i: -scores[i])[:count])
    tp = sum(labels[i] for i in chosen)
    fp = count - tp
    fn = sum(labels) - tp
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
