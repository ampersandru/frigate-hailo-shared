"""Keep CLIP and native semantic search vectors in distinct index generations."""

import json
import os
import tempfile
from pathlib import Path

HAILO_MODEL = "hailo_clip_vit_b32"


def ensure_search_space(db, config_dir: str, selected: str, reindex: bool) -> None:
    """Require explicit reindex consent before crossing the Hailo vector boundary."""
    path = Path(config_dir) / ".semantic-search-model.json"
    previous = json.loads(path.read_text())["model"] if path.exists() else None
    if previous is None and selected != HAILO_MODEL:
        return
    crossing = previous != selected and HAILO_MODEL in (previous, selected)
    if crossing:
        populated = any(
            db.execute_sql(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("vec_thumbnails", "vec_descriptions")
        )
        if populated and not reindex:
            raise ValueError(
                "Changing Hailo semantic search model requires semantic_search.reindex: true; "
                "existing image/text vectors cannot be mixed"
            )
        if populated:
            # The maintainer's explicit startup reindex regenerates historical events.
            # Clear old vectors now so no search can observe a mixed generation.
            db.drop_embeddings_tables()
            db.create_embeddings_tables()
    if previous == selected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump({"model": selected}, output)
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
