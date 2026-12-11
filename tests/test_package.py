import archon


def test_archon_package_is_importable() -> None:
    assert archon.__name__ == "archon"
