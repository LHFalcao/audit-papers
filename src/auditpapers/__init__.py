"""audit.papers: auditable time-series forecasting research.

Every number in a report must lead, through a queryable chain, to the saved
predictions, the metric formula, the configuration, the dataset hash and the
code that produced it.
"""

__version__ = "0.0.1"
# What the program tells a server it is, in every request it sends.
USER_AGENT = f"auditpapers/{__version__}"
