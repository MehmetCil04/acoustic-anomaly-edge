"""Official baseline results on the development set, in percent.

Mean of 10 trials, from the DCASE 2020 Task 2 task page
(https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds),
section "Results for the development dataset".
"""

BASELINE = {
    "fan": {
        "id_00": (54.41, 49.37),
        "id_02": (73.40, 54.81),
        "id_04": (61.61, 53.26),
        "id_06": (73.92, 52.35),
        "average": (65.83, 52.45),
    },
    "pump": {
        "id_00": (67.15, 56.74),
        "id_02": (61.53, 58.10),
        "id_04": (88.33, 67.10),
        "id_06": (74.55, 58.02),
        "average": (72.89, 59.99),
    },
}
