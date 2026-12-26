"""A small REINFORCE gradient check with synthetic regions and no dependencies."""

from math import exp, log


def softmax(logits):
    shifted = [exp(x - max(logits)) for x in logits]
    return [x / sum(shifted) for x in shifted]


def sample_region(probabilities, draw):
    if not 0 <= draw < 1:
        raise ValueError("draw must be in [0, 1)")
    total = 0.0
    for i, p in enumerate(probabilities):
        total += p
        if draw < total:
            return i
    return len(probabilities) - 1


def gradient(logits, action, advantage):
    """Derivative of -advantage * log p(action) with a fixed advantage."""
    return [advantage * (p - int(i == action))
            for i, p in enumerate(softmax(logits))]


def finite_difference(logits, action, advantage, eps=1e-5):
    def loss(x):
        return -advantage * log(softmax(x)[action])
    result = []
    for i in range(len(logits)):
        a, b = list(logits), list(logits)
        a[i] += eps
        b[i] -= eps
        result.append((loss(a) - loss(b)) / (2 * eps))
    return result


def demo():
    logits = [log(x) for x in (0.60, 0.25, 0.15)]
    probs = softmax(logits)
    chosen = sample_region(probs, 0.70)
    modal = probs.index(max(probs))
    print(f"Highest probability: region {modal} | Sampled: region {chosen}")
    for label, action in [("Sampled", chosen), ("Argmax", modal)]:
        grad = gradient(logits, action, 1.0)
        updated = softmax([x - 0.5 * g for x, g in zip(logits, grad)])
        print(f"{label:7s} update: p(sampled) {probs[chosen]:.3f} -> {updated[chosen]:.3f}")


if __name__ == "__main__":
    demo()
