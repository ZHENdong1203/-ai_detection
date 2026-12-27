"""Display-only compatibility for historical records with variable schemas."""
import pandas as pd
import pyarrow as pa


def arrow_safe_records(records):
    """Keep Arrow-compatible columns unchanged; stringify incompatible ones.

    Neither the source records nor values used in CSV/metric calculations change.
    Nulls remain null, and numeric columns retain numeric sorting.
    """
    frame = pd.DataFrame(records).copy()
    for column in frame.columns:
        values = frame[column]
        if not pd.api.types.is_object_dtype(values.dtype):
            continue
        try:
            pa.array(values, from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            frame[column] = values.astype("string")
    return frame
