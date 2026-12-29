"""The ETTh1 / ETTh2 split of the usual benchmark loaders, for tests that set the code against it.

A run takes its split from the protocol or the dataset manifest, never from here.
"""

from auditpapers.data.windows import Split

ETTH_ROWS = 17420


def etth_split() -> Split:
    """The 12 / 4 / 4 month split used for ETTh1 and ETTh2 (months of 30 days)."""
    month = 30 * 24
    return Split((0, 12 * month), (12 * month, 16 * month), (16 * month, 20 * month))
