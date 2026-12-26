from server import proof_check


def test_proof_check_separates_listed_only_skills():
    text = "Skills\nPython, Docker\nProjects\nBuilt an API in Python."
    assert proof_check(text, ["docker", "python"]) == {"used": ["python"], "unproven": ["docker"]}


def test_proof_check_without_project_heading():
    assert proof_check("Skills\nPython", ["python"]) is None
