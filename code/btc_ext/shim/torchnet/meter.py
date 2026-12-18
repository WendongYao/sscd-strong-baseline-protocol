class AverageValueMeter:
    """Running mean of the added values (same .add / .mean / .value / .reset use as torchnet's)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n, self.sum, self.mean = 0, 0.0, float("nan")

    def add(self, value, n=1):
        self.sum += float(value) * n
        self.n += n
        self.mean = self.sum / self.n

    def value(self):
        return self.mean, float("nan")
