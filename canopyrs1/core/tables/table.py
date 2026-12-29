"""The base of every table: a (Geo)DataFrame with an id column and links to parent tables."""

from collections.abc import Sequence

import pandas as pd

from canopyrs1.core.tables.contracts import Schema


class Table:
    """A (Geo)DataFrame whose ``id_column`` says which thing each row is. The ids are given once: a
    table built without them numbers its rows from 0, and the tables made from it keep them.

    A table can be linked to parent tables, the tables its rows came from. Each subclass sets its
    parents in its ``__init__``, as plain attributes, and checks their ids with
    ``_check_parent_ids``.

    A table's rows are never removed or reordered: a step that keeps some rows makes a new table
    (see each table's ``select``). A parent id is the parent row's position in the parent table.
    """

    id_column = None

    def __init__(self, df: pd.DataFrame):
        """Wrap ``df``, numbering its rows from 0 in ``id_column`` if it doesn't have that column
        yet."""
        if self.id_column not in df.columns:
            df[self.id_column] = range(len(df))
        self.df = df

    def _check_parent_ids(self, column: str, parent: "Table | None") -> None:
        """Raise a ValueError if an id in ``column`` is outside ``parent``, the table these ids
        point to. Does nothing if ``parent`` is None."""
        if parent is None:
            return
        ids = self.df[column].dropna()
        if len(ids) and (ids.min() < 0 or ids.max() >= len(parent)):
            raise ValueError(
                f"{type(self).__name__}.{column} has ids outside its parent "
                f"{type(parent).__name__}, which has {len(parent)} rows"
            )

    def _select_rows(self, ids: Sequence[int], columns: dict[str, object] | None) -> pd.DataFrame:
        """Return a copy of the rows ``ids``, with ``columns`` set: one value for every row, or
        one per row. Raises a ValueError if an id isn't a row of this table, or if a column has
        another number of values."""
        ids = list(ids)
        if ids and (min(ids) < 0 or max(ids) >= len(self.df)):
            raise ValueError(
                f"Can't select rows outside this {type(self).__name__} table, which has "
                f"{len(self.df)} rows"
            )
        rows = self.df.iloc[ids].reset_index(drop=True)
        for column, values in (columns or {}).items():
            if pd.api.types.is_list_like(values) and len(values) != len(rows):
                raise ValueError(
                    f"The column {column!r} has {len(values)} values for {len(rows)} rows"
                )
            rows[column] = values
        return rows

    def has_column(self, column: str) -> bool:
        """Return whether this table has ``column`` with at least one value that isn't missing (an
        empty table only needs to have the column)."""
        return column in self.df.columns and (self.df.empty or self.df[column].notna().any())

    @property
    def has_crs(self) -> bool:
        """Whether this table's geometries are in a CRS. Tables without geometry, or with
        geometries in pixel coordinates, have none."""
        return getattr(self.df, "crs", None) is not None

    def schema(self) -> Schema:
        """Return what this table offers, as a Schema: its columns with values (see
        ``has_column``) and whether it is in a CRS. Objects add the type of their images."""
        columns = {column for column in self.df.columns if self.has_column(column)}
        return Schema(columns=columns, has_crs=self.has_crs)

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.df)} rows)"
