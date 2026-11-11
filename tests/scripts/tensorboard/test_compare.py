from scripts.tensorboard.compare import compare_scalars


def test_compare_scalars_candidate_subset_ignores_reference_only_steps() -> None:
    reference = {('training/loss', 1): (0.0, 1.0), ('training/loss', 2): (0.0, 2.0)}
    candidate = {('training/loss', 2): (0.0, 2.0)}

    assert (
        compare_scalars(
            reference,
            candidate,
            set(),
            0.5,
            candidate_subset=True,
        )
        == []
    )


def test_compare_scalars_candidate_subset_rejects_candidate_only_steps() -> None:
    reference = {('training/loss', 1): (0.0, 1.0)}
    candidate = {('training/loss', 1): (0.0, 1.0), ('training/loss', 2): (0.0, 2.0)}

    mismatches = compare_scalars(
        reference,
        candidate,
        set(),
        0.5,
        candidate_subset=True,
    )

    assert mismatches == ["unexpected in candidate: ('training/loss', 2)"]


def test_compare_scalars_ignores_selected_steps() -> None:
    reference = {('training/epoch_time', 11): (0.0, 1.0), ('training/epoch_time', 12): (0.0, 2.0)}
    candidate = {('training/epoch_time', 11): (0.0, 5.0), ('training/epoch_time', 12): (0.0, 2.0)}

    mismatches = compare_scalars(
        reference,
        candidate,
        {'training/epoch_time'},
        0.5,
        ignore_steps={('training/epoch_time', 11)},
    )

    assert mismatches == []
