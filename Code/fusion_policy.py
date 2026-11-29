"""Optional local overlap relation; independent of evaluation labels."""
def can_partition(candidate, existing, containment_min=.9, area_ratio_max=.5):
    overlap = candidate.intersection(existing).area
    # A smaller, almost-contained candidate can refine an over-broad map object.
    # Similar-size duplicates and ambiguous partial overlaps remain excluded.
    return (candidate.area > 0 and existing.area > 0
            and overlap / candidate.area >= containment_min
            and candidate.area / existing.area <= area_ratio_max)
