import numpy as np
from typing import List, Sequence, Tuple

# A patient selection is represented as (type_label, index_in_type_list)
Selection = List[Tuple[str, int]]


def _sorted_indices(values: Sequence[int], descending: bool = True) -> List[int]:
    """Return indices that would sort the list by value."""
    return list(np.argsort(values)[::-1] if descending else np.argsort(values))


def choose_patients(
    action: int, easy_waiting: Sequence[int], hard_waiting: Sequence[int], capacity: int
) -> Selection:
    """Return an ordered list of patients to attempt matches for.

    Actions:
        0: Efficiency first (easy before hard)
        1: Longest waiting overall
        2: Hard-first (longest hard first)
        3: Balanced (alternate by longest wait)
    """
    selection: Selection = []
    cap = capacity

    easy_indices = _sorted_indices(easy_waiting)
    hard_indices = _sorted_indices(hard_waiting)

    if cap <= 0:
        return selection

    if action == 0:
        # Efficiency: attempt easy matches first to maximize expected throughput
        for idx in easy_indices:
            if len(selection) >= cap:
                break
            selection.append(("easy", idx))
        for idx in hard_indices:
            if len(selection) >= cap:
                break
            selection.append(("hard", idx))
    elif action == 1:
        # Longest waiting overall
        combined = [("easy", idx, easy_waiting[idx]) for idx in range(len(easy_waiting))]
        combined += [("hard", idx, hard_waiting[idx]) for idx in range(len(hard_waiting))]
        combined.sort(key=lambda x: x[2], reverse=True)
        for patient_type, idx, _ in combined[:cap]:
            selection.append((patient_type, idx))
    elif action == 2:
        # Hard-first, prioritize longest-waiting hard patients
        for idx in hard_indices:
            if len(selection) >= cap:
                break
            selection.append(("hard", idx))
        for idx in easy_indices:
            if len(selection) >= cap:
                break
            selection.append(("easy", idx))
    else:
        # Balanced: alternate between types by longest waiting
        ei, hi = 0, 0
        while len(selection) < cap and (ei < len(easy_indices) or hi < len(hard_indices)):
            take_hard = False
            if hi < len(hard_indices):
                if ei < len(easy_indices):
                    # Choose the type with the larger waiting time at the frontier
                    take_hard = hard_waiting[hard_indices[hi]] >= easy_waiting[easy_indices[ei]]
                else:
                    take_hard = True
            if take_hard:
                selection.append(("hard", hard_indices[hi]))
                hi += 1
            elif ei < len(easy_indices):
                selection.append(("easy", easy_indices[ei]))
                ei += 1

    return selection

