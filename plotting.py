"""Common dbfplot setup and checked exports for the analysis scripts."""

import dbfplot as db
import matplotlib.pyplot as plt

db.use()


def map_label(ax, text, **kwargs):
    """Keep in-panel labels legible on both hot and cold gas."""
    db.outline(db.context(ax, text, color="white", bbox=None, **kwargs), color="0.08", width=2.2)


def save(fig, path):
    # These multi-panel comparisons deliberately use a wider canvas.
    db.savefig(fig, path, profile="paper", strict=True, ignore=("figure.size",))
    plt.close(fig)
