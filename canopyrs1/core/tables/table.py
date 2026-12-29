"""The base of every table: a (Geo)DataFrame with an id column."""

from collections.abc import Sequence

import pandas as pd

from canopyrs1.core.tables.contracts import Schema


class Table:
    """A (Geo)DataFrame whose ``id_column`` says which thing each row is. The ids are given once: a
    table built without them numbers its rows from 0, and the tables made from it keep them.

    Tables point to each other by id only: a row that belongs to a row of another table has its id,
    in a column of the same name (``check_ids`` checks they are there).

    A table's rows are never removed or reordered: a step that keeps some rows makes a new table
    (see each table's ``select``).
    """

    id_column = None
    view_columns = ()  # what tells apart rows with the same id, such as their date

    def __init__(self, df: pd.DataFrame):
        """Wrap ``df``, numbering its rows from 0 in ``id_column`` if it doesn't have that column
        yet. Raises a ValueError if two rows have the same id and the same ``view_columns``: they
        would be the same thing twice."""
        if self.id_column not in df.columns:
            df[self.id_column] = range(len(df))
        key = [self.id_column, *(column for column in self.view_columns if column in df.columns)]
        repeated = df.loc[df.duplicated(key), self.id_column].unique().tolist()
        if repeated:
            raise ValueError(
                f"{type(self).__name__} has several rows with the same {', '.join(key)}, for the "
                f"{self.id_column} {repeated[:5]}: give each thing its own {self.id_column}"
            )
        self.df = df

    def check_ids(self, other: "Table") -> None:
        """Raise a ValueError if a row of this table has no id of ``other``, or one that isn't in
        it: ``objects.check_ids(tiles)`` checks each object's ``tile_id``."""
        column = other.id_column
        if column not in self.df.columns or not self.df[column].isin(other.df[column]).all():
            raise ValueError(
                f"Every row of {type(self).__name__} needs a {column} that is in the "
                f"{type(other).__name__} given"
            )

    def _select_rows(
        self,
        positions: Sequence[int],
        columns: dict[str, object] | None,
    ) -> pd.DataFrame:
        """Return a copy of the rows at ``positions``, with ``columns`` set: one value for every
        row, or one per row. Raises a ValueError if a position is outside this table, or if a
        column has another number of values."""
        positions = list(positions)
        if positions and (min(positions) < 0 or max(positions) >= len(self.df)):
            raise ValueError(
                f"Can't select rows outside this {type(self).__name__} table, which has "
                f"{len(self.df)} rows"
            )
        rows = self.df.iloc[positions].reset_index(drop=True)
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
        ``has_column``) and whether it is in a CRS."""
        columns = {column for column in self.df.columns if self.has_column(column)}
        return Schema(columns=columns, has_crs=self.has_crs)

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.df)} rows)"
