"""Independent V3 processes on D54. Wait for the joined experiments to hand off the card."""
from tools import rf_anchor27 as anchor
from tools.rf_pool import check, sha

AFTER = "02e1c7d986cddf7ad217fb503a722b66b1ab9daddb9dbd60525b844a853d96db"


def jobs(root):
    check(sha(root.parent/"full27/plan.json") == AFTER, "separate device handoff")
    anchor.validate(root)
    return anchor.design("B0")


def measure(root, folder, job):
    return anchor.measure(root, folder, job)
