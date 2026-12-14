"""Steps shared by the pipelines that retrain on the corrections made in the app."""

from typing import Annotated

from zenml import step


@step(enable_cache=False)
def fingerprint_feedback(feedback_dir: str) -> Annotated[str, "feedback_fingerprint"]:
    """Never cached: it is the input that tells the next step's cache whether the reviews changed."""
    from sam_plat import feedback

    return feedback.fingerprint(feedback_dir)
